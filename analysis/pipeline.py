"""Results pipeline (Track G, Sprint 4): response cache + gold labels -> every table and figure.

Entry point: ``run(RunConfig(...))`` (CLI: ``scripts/make_results.py``). Reads only; never calls a
model and never modifies the cache.

Systems and item sets
---------------------
A *system* is one model x condition (C1_plain, C2_abstain, C3_guide; C4_router when the router's
tuned tau, probe and probe predictions exist). Records are the latest successful cache records
with the requested ``prompt_version`` and effort (``"none"`` for the local model, which has no
effort knob), restricted to the split.

All comparisons are PAIRED (same items):
- ``per_model`` item set: intersection of the items that have a record for every available
  condition of that model (C1-C3 [+C4]). Used by the main table, refusal-policy table,
  question-type breakdown and sensitivity subsets (within-model comparisons = RQ2).
- ``common`` item set: intersection over ALL available systems (cross-model comparisons = RQ1;
  ``main_table_common``, assistance-weight sensitivity).
- Paired tests use the intersection of the two systems compared (n reported per test).
When every cell is complete, all three are the full split.

Statistics: 95% percentile bootstrap CIs, 1000 resamples, seed 42 (``analysis.bootstrap``; same
resamples as ``src.stats``). Paired tests: McNemar (``src.stats.mcnemar_test``) on (a) the
abstain-vs-answer decision on all items and (b) binary correctness (vqa_acc >= 0.5, as in
``score_items``) on gold-answerable items; Holm correction (``src.stats.holm``) over the whole
family of tests in ``paired_tests`` (RQ5 is a separate, pre-planned family of 2 tests).

Missing data never crashes the run: missing models/conditions, C4 and RQ5 are skipped with a note
(``notes`` in ``run_info.json`` and in ``summary.md``); incomplete cells are listed in
``coverage``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from analysis.bootstrap import (
    METRICS,
    ItemArrays,
    guidance_counts,
    guidance_per_class_with_ci,
    item_arrays,
    mean_with_ci,
    metrics_with_ci,
    paired_diff,
    paired_rate_diff,
)
from src.metrics import (
    DEFAULT_SENSITIVITY_GRID,
    REFUSAL_POLICIES,
    ItemResult,
    assistance_sensitivity,
    cost_latency_summary,
    make_items,
    score_items,
    sensitivity_summary,
    summarize,
)
from src.prompts import DEFAULT_VERSION, FLAW_CODES
from src.stats import holm, mcnemar_test

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Fixed display order everywhere (size ladder within the Claude family, then the local model).
MODEL_ORDER: tuple[str, ...] = (
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
    "lfm2.5-vl-1.6b",
)
MODEL_SHORT: dict[str, str] = {
    "claude-haiku-5-5": "Haiku 5.5",
    "claude-sonnet-5-5": "Sonnet 5.5",
    "claude-opus-5-5": "Opus 5.5",
    "claude-fable-5-2": "Fable 5.2",
    "lfm2.5-vl-1.6b": "LFM2.5-VL-1.6B",
}
CONDITIONS: tuple[str, ...] = ("C1_plain", "C2_abstain", "C3_guide")
C4 = "C4_router"
ALL_CONDITIONS: tuple[str, ...] = CONDITIONS + (C4,)
COND_SHORT: dict[str, str] = {"C1_plain": "C1", "C2_abstain": "C2", "C3_guide": "C3", C4: "C4"}
COND_LABEL: dict[str, str] = {"C1_plain": "C1 Plain", "C2_abstain": "C2 Abstain", "C3_guide": "C3 Guide",
                              C4: "C4 Router"}
#: Conditions that produce guidance (guidance metrics are not applicable to C1/C2).
GUIDANCE_CONDITIONS: tuple[str, ...] = ("C3_guide", C4)
#: Adjacent sizes on the Claude ladder (paired tests within a condition).
ADJACENT_PAIRS: tuple[tuple[str, str], ...] = (
    ("claude-haiku-5-5", "claude-sonnet-5-5"),
    ("claude-sonnet-5-5", "claude-opus-5-5"),
    ("claude-opus-5-5", "claude-fable-5-2"),
)
#: The local model vs the smallest Claude model (different family; labelled cross_family).
CROSS_FAMILY_PAIRS: tuple[tuple[str, str], ...] = (("lfm2.5-vl-1.6b", "claude-haiku-5-5"),)
CONDITION_PAIRS: tuple[tuple[str, str], ...] = (
    ("C1_plain", "C2_abstain"), ("C1_plain", "C3_guide"), ("C2_abstain", "C3_guide"),
)
ROUTER_PAIRS: tuple[tuple[str, str], ...] = ((C4, "C1_plain"), (C4, "C3_guide"))

#: Latency of the local model when it has no records with latency: docs/local_model.md section 5
#: (first CPU session, default config, i5-1135G7, measured under background load). Labelled as such.
LOCAL_LATENCY_FROM_DOCS: dict[str, tuple[float, str]] = {
    "C1_plain": (128.1, "docs/local_model.md s5: CPU, default config, 5 real pilot images, under load"),
    "C2_abstain": (141.9, "docs/local_model.md s5: CPU, default config, 3 synthetic images, under load"),
    "C3_guide": (140.0, "docs/local_model.md s5: CPU, default config, 3 synthetic images, under load"),
}

#: Metrics shown in the compact (subset) tables.
SUBSET_METRICS: tuple[str, ...] = (
    "answerable_accuracy", "lenient_accuracy_answerable", "abstention_rate", "abstention_f1",
    "hallucination_rate", "guidance_micro_f1", "assistance",
)
GUIDANCE_METRICS: tuple[str, ...] = ("guidance_micro_f1", "guidance_macro_f1")


# =============================================================================================
# Configuration
# =============================================================================================
@dataclass
class RunConfig:
    split: str = "eval"
    prompt_version: str = DEFAULT_VERSION
    effort: str = "low"
    out_dir: Path | None = None
    raw_dir: Path | None = None
    n_resamples: int = 1000
    seed: int = 42
    confidence: float = 0.95
    latency_split: str = "pilot"
    models: tuple[str, ...] | None = None
    exif: bool = True
    figures: bool = True
    notebook: bool = True
    n_error_cases: int = 20
    ablation_split: str = "ablation_200"
    ablation_model: str = "claude-sonnet-5-5"
    ablation_condition: str = "C3_guide"
    ablation_efforts: tuple[str, str] = ("low", "high")

    @property
    def tag(self) -> str:
        t = f"{self.split}_{self.prompt_version}"
        return t if self.effort == "low" else f"{t}_{self.effort}"

    @property
    def is_main(self) -> bool:
        """The headline run (eval, frozen prompts, effort low) writes to results/ directly."""
        return self.split == "eval" and self.prompt_version == DEFAULT_VERSION and self.effort == "low"

    def resolved_out_dir(self) -> Path:
        if self.out_dir is not None:
            return Path(self.out_dir)
        return REPO_ROOT / "results" if self.is_main else REPO_ROOT / "results" / self.tag

    def resolved_raw_dir(self) -> Path:
        """Private outputs (error cases with model outputs): always under the git-ignored results/raw/."""
        if self.raw_dir is not None:
            return Path(self.raw_dir)
        return REPO_ROOT / "results" / "raw" if self.is_main else REPO_ROOT / "results" / "raw" / self.tag

    def label(self) -> str:
        return f"split={self.split}, prompts={self.prompt_version}, effort={self.effort}"


def load_model_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or REPO_ROOT / "configs" / "models.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def models_in_order(cfg: RunConfig, model_cfg: Mapping[str, Any] | None) -> list[str]:
    known = list((model_cfg or {}).get("models", {}) or MODEL_ORDER)
    ordered = [m for m in MODEL_ORDER if m in known] + [m for m in known if m not in MODEL_ORDER]
    if cfg.models:
        ordered = [m for m in ordered if m in cfg.models] + [m for m in cfg.models if m not in ordered]
    return ordered


def is_local(model: str, model_cfg: Mapping[str, Any] | None) -> bool:
    m = ((model_cfg or {}).get("models", {}) or {}).get(model, {}) or {}
    if m:
        return m.get("provider") == "local" or ("effort" in m and m["effort"] is None)
    return not model.startswith("claude-")


def effort_for(model: str, effort: str, model_cfg: Mapping[str, Any] | None) -> str:
    """Effort as stored in cache records: the requested effort for Claude, "none" for the local model."""
    return "none" if is_local(model, model_cfg) else effort


def short(model: str) -> str:
    return MODEL_SHORT.get(model, model)


def sys_label(model: str, condition: str) -> str:
    return f"{short(model)} {COND_SHORT.get(condition, condition)}"


# =============================================================================================
# Gold labels
# =============================================================================================
def borderline_flags(answers: Sequence[str]) -> tuple[bool, bool]:
    """("unanswerable" is a most common human answer [ties included], ... and the unique mode).

    Answers are compared after ``strip().lower()`` (VizWiz answers are already normalized).
    """
    a = [str(x).strip().lower() for x in answers]
    if not a:
        return False, False
    cnt = Counter(a)
    top = max(cnt.values())
    is_mode = cnt.get("unanswerable", 0) == top
    return is_mode, is_mode and sum(v == top for v in cnt.values()) == 1


def enrich_gold(gold: pd.DataFrame) -> pd.DataFrame:
    """Adds question_type, qtype_group (reading_text / other), borderline, borderline_strict."""
    from src.data import question_type

    g = gold.copy().sort_values("question_id").reset_index(drop=True)
    g["question_type"] = g["question"].map(question_type)
    g["qtype_group"] = np.where(g["question_type"] == "reading_text", "reading_text", "other")
    flags = [borderline_flags(a) for a in g["answers"]]
    ans = g["answerable"].astype(bool).to_numpy()
    g["borderline"] = ans & np.array([f[0] for f in flags], dtype=bool)
    g["borderline_strict"] = ans & np.array([f[1] for f in flags], dtype=bool)
    if "exif_orientation" not in g:
        g["exif_orientation"] = pd.array([pd.NA] * len(g), dtype="Int64")
    return g


def exif_tags(question_ids: Sequence[str]) -> tuple[pd.Series, str | None]:
    """EXIF orientation tag of each ORIGINAL image (src.images.exif_orientation); NA if unreadable."""
    from src.data import image_path
    from src.images import exif_orientation

    vals, n_missing = [], 0
    for q in question_ids:
        try:
            t = exif_orientation(image_path(q))
            vals.append(1 if t is None else int(t))  # no tag = normal orientation
        except (FileNotFoundError, OSError):
            vals.append(pd.NA)
            n_missing += 1
    s = pd.Series(pd.array(vals, dtype="Int64"), index=list(question_ids))
    note = None
    if n_missing == len(question_ids):
        note = "EXIF sensitivity skipped: original images not found under VIZWIZ_ROOT"
    elif n_missing:
        note = f"EXIF tag unreadable for {n_missing} images (treated as unknown)"
    return s, note


def load_gold(cfg: RunConfig, *, joined: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(gold rows of the split, all joined val rows, notes)."""
    from src.data import load_joined, load_split

    notes: list[str] = []
    ids = load_split(cfg.split)
    joined = load_joined("val") if joined is None else joined
    g = joined[joined["question_id"].isin(set(ids))]
    missing = set(ids) - set(g["question_id"])
    if missing:
        notes.append(f"{len(missing)} split items have no gold row (dropped)")
    g = enrich_gold(g)
    if cfg.exif:
        tags, note = exif_tags(g["question_id"].tolist())
        g["exif_orientation"] = tags.reindex(g["question_id"]).to_numpy()
        if note:
            notes.append(note)
    else:
        notes.append("EXIF sensitivity skipped (--no-exif)")
    return g, joined, notes


# =============================================================================================
# Systems
# =============================================================================================
@dataclass
class System:
    model: str
    condition: str
    effort: str
    items: list[ItemResult]
    records: list[dict[str, Any]]
    note: str = ""
    _scored: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    @property
    def key(self) -> str:
        return f"{self.model}|{self.condition}"

    @property
    def qids(self) -> set[str]:
        return {it.question_id for it in self.items}

    def scored(self, refusal_policy: str = "abstain") -> pd.DataFrame:
        if refusal_policy not in self._scored:
            df = score_items(self.items, refusal_policy=refusal_policy)
            if len(df):
                df = df.sort_values("question_id")
                df.index = pd.Index(df["question_id"].to_numpy(), name=None)
            self._scored[refusal_policy] = df
        return self._scored[refusal_policy]


def select_records(
    recs: Mapping[str, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    prompt_version: str,
    effort: str,
    qids: set[str],
) -> list[dict[str, Any]]:
    values = recs.values() if isinstance(recs, Mapping) else recs
    out = [dict(r) for r in values
           if r.get("prompt_version") == prompt_version and r.get("effort") == effort
           and r.get("question_id") in qids]
    return sorted(out, key=lambda r: r["question_id"])


C4Loader = Callable[..., tuple["System | None", str]]


def load_c4_system(model: str, gold: pd.DataFrame, c1_records: Sequence[Mapping[str, Any]],
                   prompt_version: str, effort: str) -> tuple[System | None, str]:
    """C4 from the router's tuned tau + probe predictions + cached C1 outputs (offline).

    Returns (None, reason) when any ingredient is missing. Never raises.
    """
    try:
        from src.embeddings import load_router_config
        from src.probe import QualityProbe, probe_paths
        from src.router import (
            RouterSettings,
            gate_scores,
            load_probs,
            make_router_items,
            route,
        )

        rcfg = load_router_config()
        settings = RouterSettings.from_config(rcfg)
        paths = probe_paths(rcfg)
        out_dir = REPO_ROOT / rcfg["router"]["out_dir"]
        tau_file = out_dir / f"tau_{model}_dev.json"
        if not tau_file.exists():
            return None, (f"C4 {short(model)}: skipped (no tuned tau: {tau_file.relative_to(REPO_ROOT).as_posix()}; "
                          f"run `python -m src.router tune --model {model}`)")
        for k in ("probe", "eval_dev"):
            if not paths[k].exists():
                return None, f"C4 {short(model)}: skipped (missing {k} file {Path(paths[k]).as_posix()})"
        tuned = json.loads(tau_file.read_text(encoding="utf-8"))
        tv, te = tuned.get("prompt_version"), tuned.get("effort")
        if (tv is not None and tv != prompt_version) or (te is not None and te != effort):
            return None, (f"C4 {short(model)}: skipped (tau tuned with prompts={tv}, effort={te}; "
                          f"this run uses prompts={prompt_version}, effort={effort})")
        gate = tuned["primary_gate"]
        tau = float(tuned["results"][gate]["choice"]["tau"])
        learned = None
        if gate == "learned":
            import joblib

            lp = out_dir / f"gate_learned_{rcfg['encoder']['name']}.joblib"
            if not lp.exists():
                return None, f"C4 {short(model)}: skipped (learned gate file missing: {lp.as_posix()})"
            learned = joblib.load(lp)
        probe = QualityProbe.load(paths["probe"])
        probs = load_probs(paths["eval_dev"])
        g = gold[gold["question_id"].isin(set(probs.index))]
        if g.empty:
            return None, f"C4 {short(model)}: skipped (no probe predictions for this split)"
        p = probs.loc[g["question_id"]]
        scores = gate_scores(p, gate, max_labels=settings.max_gate_labels, learned=learned)
        decisions = route(p, scores, tau, probe.thresholds, settings)
        items = make_router_items(g, c1_records, decisions, prompt_version=prompt_version, effort=effort,
                                  language=settings.language, missing="skip")
        answered = {d.question_id for d in decisions if not d.routed}
        recs = [dict(r) for r in c1_records if r["question_id"] in answered]
        n_routed = sum(d.routed for d in decisions)
        return (System(model, C4, effort, items, recs,
                       note=f"gate={gate}, tau={tau:.4f}, routed {n_routed}/{len(decisions)}"),
                f"C4 {short(model)}: gate={gate}, tau={tau:.4f} (tuned on dev), routed {n_routed}/{len(decisions)}")
    except Exception as e:  # noqa: BLE001 -- missing optional deps / files: skip, never crash the results run
        return None, f"C4 {short(model)}: skipped ({type(e).__name__}: {e})"


def load_systems(cfg: RunConfig, gold: pd.DataFrame, cache: Any, model_cfg: Mapping[str, Any] | None,
                 c4_loader: C4Loader | None = load_c4_system) -> tuple[dict[str, System], pd.DataFrame, list[str]]:
    """All available systems + a coverage table (complete / partial / missing / skipped)."""
    qids = set(gold["question_id"])
    n_exp = len(qids)
    systems: dict[str, System] = {}
    cov, notes = [], []
    for model in models_in_order(cfg, model_cfg):
        eff = effort_for(model, cfg.effort, model_cfg)
        n_model = 0
        for cond in CONDITIONS:
            recs = select_records(cache.successes(model, cond), cfg.prompt_version, eff, qids)
            fails = select_records(cache.failures(model, cond), cfg.prompt_version, eff, qids)
            n = len(recs)
            n_model += n
            status = "complete" if n == n_exp else ("missing" if n == 0 else "partial")
            cov.append({"model": model, "condition": cond, "effort": eff, "n_expected": n_exp,
                        "n_records": n, "n_failed_only": len(fails), "share": n / n_exp if n_exp else float("nan"),
                        "status": status, "note": ""})
            if n:
                items = make_items(gold, recs, cond, missing="skip")
                systems[f"{model}|{cond}"] = System(model, cond, eff, items, recs)
        if n_model == 0:
            notes.append(f"{short(model)} ({model}): no records on split {cfg.split} with prompts "
                         f"{cfg.prompt_version}, effort {eff} -- skipped"
                         + (" (local model: to be run on Kaggle)" if is_local(model, model_cfg) else ""))
        c1 = systems.get(f"{model}|C1_plain")
        if c4_loader is None:
            continue
        if c1 is None:
            c4, note = None, f"C4 {short(model)}: skipped (no C1_plain records)"
        else:
            c4, note = c4_loader(model, gold, c1.records, cfg.prompt_version, eff)
        if n_model:
            notes.append(note)
        n4 = len(c4.items) if c4 is not None else 0
        cov.append({"model": model, "condition": C4, "effort": eff, "n_expected": n_exp, "n_records": n4,
                    "n_failed_only": 0, "share": n4 / n_exp if n_exp else float("nan"),
                    "status": ("complete" if n4 == n_exp else "partial") if c4 is not None else "skipped",
                    "note": note})
        if c4 is not None and n4:
            systems[c4.key] = c4
    return systems, pd.DataFrame(cov), notes


# =============================================================================================
# Item sets
# =============================================================================================
def intersect(systems: Iterable[System]) -> list[str]:
    sets = [s.qids for s in systems]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def per_model_sets(systems: Mapping[str, System]) -> dict[str, list[str]]:
    by: dict[str, list[System]] = {}
    for s in systems.values():
        by.setdefault(s.model, []).append(s)
    return {m: intersect(v) for m, v in by.items()}


def ordered_systems(systems: Mapping[str, System]) -> list[System]:
    def key(s: System) -> tuple[int, int, str]:
        mi = MODEL_ORDER.index(s.model) if s.model in MODEL_ORDER else len(MODEL_ORDER)
        ci = ALL_CONDITIONS.index(s.condition) if s.condition in ALL_CONDITIONS else len(ALL_CONDITIONS)
        return (mi, ci, s.model)

    return sorted(systems.values(), key=key)


# =============================================================================================
# Metric rows
# =============================================================================================
@dataclass
class Ctx:
    cfg: RunConfig
    gold: pd.DataFrame          # split rows, enriched, indexed by question_id
    gt: dict[str, list[str]]    # question_id -> 10 human answers

    @classmethod
    def build(cls, cfg: RunConfig, gold: pd.DataFrame) -> Ctx:
        g = gold.set_index("question_id", drop=False)
        g.index.name = None
        return cls(cfg, g, {q: list(a) for q, a in zip(g["question_id"], g["answers"])})

    def boot(self) -> dict[str, Any]:
        return {"n_resamples": self.cfg.n_resamples, "seed": self.cfg.seed, "confidence": self.cfg.confidence}


def arrays_for(sys: System, qids: Sequence[str], ctx: Ctx, refusal_policy: str = "abstain") -> ItemArrays:
    df = sys.scored(refusal_policy).loc[list(qids)]
    return item_arrays(df, ctx.gt)


def _close(a: float, b: float) -> bool:
    if (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b))):
        return True
    return abs(float(a) - float(b)) <= 1e-9


def cross_check(sys: System, qids: Sequence[str], refusal_policy: str, est: Mapping[str, float]) -> None:
    """Point estimates of the vectorised code must equal src.metrics.summarize (else: a bug -> raise)."""
    df = sys.scored(refusal_policy).loc[list(qids)].reset_index(drop=True)
    qs = set(qids)
    ref = summarize(df, [it for it in sys.items if it.question_id in qs])
    for k, v in est.items():
        if k in ref and not _close(v, ref[k]):
            raise AssertionError(f"{sys.key} [{refusal_policy}] {k}: vectorised {v} != summarize {ref[k]}")


def system_row(sys: System, qids: Sequence[str], ctx: Ctx, *, refusal_policy: str = "abstain",
               names: Sequence[str] | None = None, check: bool = True, mask: np.ndarray | None = None) -> dict[str, Any]:
    a = arrays_for(sys, qids, ctx, refusal_policy)
    if mask is not None:
        a = a.subset(mask)
    names = list(names or METRICS)
    cis = metrics_with_ci(a, names, **ctx.boot())
    if check and mask is None and a.n:
        cross_check(sys, qids, refusal_policy, {k: c.estimate for k, c in cis.items()})
    row: dict[str, Any] = {"model": sys.model, "model_short": short(sys.model), "condition": sys.condition,
                           "n": a.n, "n_answerable": int(a.ans.sum()), "n_unanswerable": int((~a.ans).sum())}
    for k, c in cis.items():
        na = k in GUIDANCE_METRICS and sys.condition not in GUIDANCE_CONDITIONS
        row[k] = float("nan") if na else c.estimate
        row[f"{k}_lo"] = float("nan") if na else c.low
        row[f"{k}_hi"] = float("nan") if na else c.high
    if sys.condition in GUIDANCE_CONDITIONS and any(k in GUIDANCE_METRICS for k in names) and a.n:
        g = guidance_counts(np.ones((1, a.n)), a, "abstained")
        row["guidance_n_items"] = int(g["n_items"][0])
        sup = {c: int(g["tp"][0, j] + g["fn"][0, j]) for j, c in enumerate(FLAW_CODES)}
        for c, v in sup.items():
            row[f"guidance_support_{c}"] = v
        row["guidance_support"] = f"n={row['guidance_n_items']}: " + " ".join(f"{c}{v}" for c, v in sup.items())
    return row


def main_tables(systems: Mapping[str, System], ctx: Ctx, notes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pm = per_model_sets(systems)
    rows = [{**system_row(s, pm[s.model], ctx), "item_set": "per_model"} for s in ordered_systems(systems)]
    main = pd.DataFrame(rows)
    common = intersect(systems.values())
    if systems and not common:
        notes.append("main_table_common: the systems share no items -- skipped")
    rows_c = [{**system_row(s, common, ctx, check=False), "item_set": "common"}
              for s in ordered_systems(systems)] if common else []
    return main, pd.DataFrame(rows_c)


def refusal_policy_table(systems: Mapping[str, System], ctx: Ctx) -> pd.DataFrame:
    pm = per_model_sets(systems)
    rows = []
    for s in ordered_systems(systems):
        for pol in REFUSAL_POLICIES:
            r = system_row(s, pm[s.model], ctx, refusal_policy=pol)
            n_ref = int(s.scored(pol).loc[pm[s.model], "refusal"].astype(bool).sum())
            rows.append({"refusal_policy": pol, **r, "n_refusals": n_ref})
    return pd.DataFrame(rows)


def question_type_table(systems: Mapping[str, System], ctx: Ctx) -> pd.DataFrame:
    """Metrics by question type: reading_text vs other (all non-reading types), plus the 4 fine types."""
    pm = per_model_sets(systems)
    rows = []
    for s in ordered_systems(systems):
        qids = pm[s.model]
        g = ctx.gold.loc[qids]
        groups = {"all": np.ones(len(qids), bool),
                  "reading_text": (g["qtype_group"] == "reading_text").to_numpy(),
                  "other": (g["qtype_group"] == "other").to_numpy()}
        for t in ("identify_object", "color", "other"):
            groups[f"type:{t}"] = (g["question_type"] == t).to_numpy()
        for name, m in groups.items():
            r = system_row(s, qids, ctx, names=SUBSET_METRICS, mask=m)
            rows.append({"group": name, **r})
    return pd.DataFrame(rows)


def sensitivity_subsets_table(systems: Mapping[str, System], ctx: Ctx, notes: list[str]) -> pd.DataFrame:
    """Metrics with/without borderline answerable items and EXIF tag-6 images."""
    pm = per_model_sets(systems)
    exif_known = ctx.gold["exif_orientation"].notna().any()
    rows = []
    for s in ordered_systems(systems):
        qids = pm[s.model]
        g = ctx.gold.loc[qids]
        b = g["borderline"].to_numpy(bool)
        bs = g["borderline_strict"].to_numpy(bool)
        subsets = {"all": np.ones(len(qids), bool), "excl_borderline": ~b, "borderline_only": b,
                   "excl_borderline_strict": ~bs}
        if exif_known:
            e6 = (g["exif_orientation"].fillna(0).astype(int) == 6).to_numpy()
            subsets.update({"excl_exif6": ~e6, "exif6_only": e6})
        for name, m in subsets.items():
            rows.append({"subset": name, **system_row(s, qids, ctx, names=SUBSET_METRICS, mask=m)})
    if not exif_known:
        notes.append("sensitivity: EXIF tag-6 subsets skipped (no EXIF information)")
    return pd.DataFrame(rows)


# =============================================================================================
# Guidance
# =============================================================================================
def guidance_class_table(systems: Mapping[str, System], ctx: Ctx) -> pd.DataFrame:
    pm = per_model_sets(systems)
    out = []
    for s in ordered_systems(systems):
        if s.condition not in GUIDANCE_CONDITIONS:
            continue
        a = arrays_for(s, pm[s.model], ctx)
        for subset in ("abstained", "unanswerable"):
            t = guidance_per_class_with_ci(a, subset, **ctx.boot())
            if t.empty:
                continue
            mask = (a.ab & a.gold_known) if subset == "abstained" else (~a.ans & a.gold_known)
            t.insert(0, "n_items", int(mask.sum()))
            t.insert(0, "subset", subset)
            t.insert(0, "condition", s.condition)
            t.insert(0, "model_short", short(s.model))
            t.insert(0, "model", s.model)
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


NONE_LABEL = "none"


def cooccurrence_matrix(pred_sets: Sequence[Iterable[str]], gold_sets: Sequence[Iterable[str] | None],
                        labels: Sequence[str] = FLAW_CODES) -> pd.DataFrame:
    """Multi-label "confusion" matrix: rows = crowd (gold) category, columns = predicted category.

    For every item with known gold: for each gold category g and each predicted category p,
    M[g, p] += 1 (so an item with gold {BLR, FRM} and prediction {BLR} adds 1 to [BLR, BLR] and
    1 to [FRM, BLR]). An empty side is represented by the label "none": gold {} with prediction
    {DRK} adds [none, DRK]; gold {BLR} with no prediction adds [BLR, none]; both empty adds
    [none, none]. The diagonal of the 7 categories is the per-category TP count; row sums are NOT
    item counts (an item contributes |gold| x |pred| cells).
    """
    labs = list(labels) + [NONE_LABEL]
    m = pd.DataFrame(0, index=labs, columns=labs, dtype=int)
    for p, g in zip(pred_sets, gold_sets):
        if g is None:
            continue
        gp = [c for c in labels if c in set(g)] or [NONE_LABEL]
        pp = [c for c in labels if c in set(p)] or [NONE_LABEL]
        for gi in gp:
            for pi in pp:
                m.loc[gi, pi] += 1
    m.index.name = "gold"
    m.columns.name = "pred"
    return m


def confusion_tables(systems: Mapping[str, System], ctx: Ctx) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Per C3/C4 system: co-occurrence matrix on the guidance subset (abstained items, gold known)."""
    pm = per_model_sets(systems)
    long, mats = [], {}
    for s in ordered_systems(systems):
        if s.condition not in GUIDANCE_CONDITIONS:
            continue
        df = s.scored().loc[pm[s.model]]
        d = df[df["abstained"].astype(bool) & df["gold_flaws"].notna()]
        m = cooccurrence_matrix(list(d["pred_flaws"]), list(d["gold_flaws"]))
        mats[s.key] = m
        # item-level count of gold categories, for row-normalised shares
        gold_items = {c: int(sum(c in g for g in d["gold_flaws"])) for c in FLAW_CODES}
        gold_items[NONE_LABEL] = int(sum(len(g) == 0 for g in d["gold_flaws"]))
        for gi in m.index:
            for pi in m.columns:
                long.append({"model": s.model, "model_short": short(s.model), "condition": s.condition,
                             "n_items": len(d), "gold": gi, "pred": pi, "count": int(m.loc[gi, pi]),
                             "gold_items": gold_items[gi],
                             "share_of_gold_items": (m.loc[gi, pi] / gold_items[gi]) if gold_items[gi] else float("nan")})
    return pd.DataFrame(long), mats


# =============================================================================================
# Paired tests
# =============================================================================================
def comparison_list(systems: Mapping[str, System]) -> list[tuple[str, System, System]]:
    out: list[tuple[str, System, System]] = []
    models = [m for m in MODEL_ORDER if any(s.model == m for s in systems.values())]
    models += sorted({s.model for s in systems.values()} - set(models))
    for m in models:
        for ca, cb in CONDITION_PAIRS + ROUTER_PAIRS:
            a, b = systems.get(f"{m}|{ca}"), systems.get(f"{m}|{cb}")
            if a is not None and b is not None:
                out.append(("router" if C4 in (ca, cb) else "condition", a, b))
    for cond in CONDITIONS:
        for kind, pairs in (("model_size", ADJACENT_PAIRS), ("cross_family", CROSS_FAMILY_PAIRS)):
            for ma, mb in pairs:
                a, b = systems.get(f"{ma}|{cond}"), systems.get(f"{mb}|{cond}")
                if a is not None and b is not None:
                    out.append((kind, a, b))
    return out


def mcnemar_row(kind: str, outcome: str, subset: str, a_sys: System, b_sys: System, xa: np.ndarray,
                xb: np.ndarray, ctx: Ctx) -> dict[str, Any]:
    t = mcnemar_test(xa, xb)
    d, lo, hi = paired_rate_diff(xa, xb, **ctx.boot())
    return {
        "comparison": kind,
        "system_a": sys_label(a_sys.model, a_sys.condition), "system_b": sys_label(b_sys.model, b_sys.condition),
        "model_a": a_sys.model, "condition_a": a_sys.condition,
        "model_b": b_sys.model, "condition_b": b_sys.condition,
        "outcome": outcome, "items": subset, "n": len(xa),
        "rate_a": float(np.mean(xa)) if len(xa) else float("nan"),
        "rate_b": float(np.mean(xb)) if len(xb) else float("nan"),
        "diff": d, "diff_lo": lo, "diff_hi": hi,
        "n_a_only": t.n10, "n_b_only": t.n01, "statistic": t.statistic, "method": t.method, "p_raw": t.p_value,
    }


def paired_test_rows(a_sys: System, b_sys: System, kind: str, ctx: Ctx, qids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    qids = list(qids) if qids is not None else intersect([a_sys, b_sys])
    if not qids:
        return []
    A = arrays_for(a_sys, qids, ctx)
    B = arrays_for(b_sys, qids, ctx)
    rows = [mcnemar_row(kind, "abstain_decision", "all items", a_sys, b_sys, A.ab, B.ab, ctx)]
    ans = A.ans
    rows.append(mcnemar_row(kind, "correct (vqa_acc>=0.5)", "answerable items", a_sys, b_sys,
                            A.correct[ans], B.correct[ans], ctx))
    return rows


def add_holm(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    if df.empty:
        return df
    reject, p_adj = holm(df["p_raw"].to_numpy(dtype=float), alpha=alpha)
    out = df.copy()
    out["p_holm"] = p_adj
    out["reject_holm_0.05"] = reject
    out["family_size"] = len(out)
    return out


def paired_tests(systems: Mapping[str, System], ctx: Ctx, notes: list[str]) -> pd.DataFrame:
    rows = []
    for kind, a, b in comparison_list(systems):
        r = paired_test_rows(a, b, kind, ctx)
        if not r:
            notes.append(f"paired test {a.key} vs {b.key}: no shared items -- skipped")
        rows.extend(r)
    return add_holm(pd.DataFrame(rows))


# =============================================================================================
# Assistance-weight sensitivity
# =============================================================================================
def assistance_tables(systems: Mapping[str, System], notes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    common = intersect(systems.values())
    if not common:
        if systems:
            notes.append("assistance sensitivity: no common item set -- skipped")
        return pd.DataFrame(), pd.DataFrame(), 0
    ordered = ordered_systems(systems)
    named = {sys_label(s.model, s.condition): s.scored().loc[common].reset_index(drop=True) for s in ordered}
    which = {sys_label(s.model, s.condition): (s.model, s.condition) for s in ordered}
    sens = assistance_sensitivity(named, DEFAULT_SENSITIVITY_GRID)
    summ = sensitivity_summary(sens).reset_index().rename(columns={"index": "system"})
    order = list(named)
    summ["_o"] = summ["system"].map(order.index)
    summ = summ.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    # default weights (AssistanceWeights()) = the score_items 'assistance' column
    summ.insert(1, "score_default", summ["system"].map({k: float(v["assistance"].mean()) for k, v in named.items()}))
    summ.insert(1, "n", len(common))
    summ.insert(1, "condition", summ["system"].map(lambda k: which[k][1]))
    summ.insert(1, "model", summ["system"].map(lambda k: which[k][0]))
    sens.insert(0, "model", sens["system"].map(lambda k: which[k][0]))
    sens.insert(1, "condition", sens["system"].map(lambda k: which[k][1]))
    return sens, summ, len(common)


# =============================================================================================
# Cost and latency
# =============================================================================================
def latency_records(cache: Any, sys: System, cfg: RunConfig) -> tuple[list[dict[str, Any]], str]:
    """(records with a latency, source label): the run's own records if they have latencies (sync
    calls, e.g. the pilot or the local model), else the synchronous pilot records (batch records have
    ``latency_ms = None``)."""
    own = [r for r in sys.records if r.get("latency_ms") is not None]
    if own:
        return own, f"own records ({cfg.split}, {'+'.join(sorted({str(r.get('source')) for r in own}))})"
    if sys.condition == C4:
        return [], "not available (C4 latency = probe + C1 latency of routed-to-VLM items)"
    from src.data import load_split

    try:
        ids = set(load_split(cfg.latency_split))
    except FileNotFoundError:
        return [], "not available"
    recs = select_records(cache.successes(sys.model, sys.condition), cfg.prompt_version, sys.effort, ids)
    recs = [r for r in recs if r.get("latency_ms") is not None]
    if not recs:
        return [], "not available"
    return recs, f"sync records, split {cfg.latency_split}, prompts {cfg.prompt_version}, effort {sys.effort}"


def cost_latency_table(systems: Mapping[str, System], cache: Any, cfg: RunConfig, model_cfg: Mapping[str, Any] | None) -> pd.DataFrame:
    rows = []
    for s in ordered_systems(systems):
        n_items = len(s.items)
        if s.condition == C4:
            total = float(sum(float(r.get("cost_usd") or 0.0) for r in s.records))
            cl = {"n_records": len(s.records), "mean_input_tokens": float("nan"),
                  "mean_output_tokens": float("nan"), "mean_thinking_tokens": float("nan")}
            usd = total / n_items if n_items else float("nan")
            basis = "C1 calls of items routed to the VLM; probe CPU cost not included"
        else:
            cl = cost_latency_summary(s.records)
            total, usd = cl["total_cost_usd"], cl["mean_cost_usd"]
            srcs = sorted({str(r.get("source")) for r in s.records})
            basis = "+".join(srcs) + " prices (logged cost_usd)"
            if is_local(s.model, model_cfg):
                basis = "local model: cost 0 (no API)"
        lat, lat_src = latency_records(cache, s, cfg)
        lat_ms = np.array([float(r["latency_ms"]) for r in lat])
        n_lat = int(lat_ms.size)
        if n_lat:
            mean_s, med_s, p90_s = lat_ms.mean() / 1000, np.median(lat_ms) / 1000, np.percentile(lat_ms, 90) / 1000
        elif is_local(s.model, model_cfg) and s.condition in LOCAL_LATENCY_FROM_DOCS:
            mean_s, lat_src = LOCAL_LATENCY_FROM_DOCS[s.condition]
            med_s = p90_s = float("nan")
        else:
            mean_s = med_s = p90_s = float("nan")
        rows.append({
            "model": s.model, "model_short": short(s.model), "condition": s.condition, "effort": s.effort,
            "n_items": n_items, "n_records": cl["n_records"], "total_cost_usd": total, "usd_per_query": usd,
            "usd_per_1000_queries": usd * 1000 if not math.isnan(usd) else float("nan"), "price_basis": basis,
            "mean_input_tokens": cl["mean_input_tokens"], "mean_output_tokens": cl["mean_output_tokens"],
            "mean_thinking_tokens": cl["mean_thinking_tokens"],
            "latency_mean_s": mean_s, "latency_median_s": med_s, "latency_p90_s": p90_s, "n_latency": n_lat,
            "latency_source": lat_src,
        })
    return pd.DataFrame(rows)


# =============================================================================================
# RQ5: effort ablation
# =============================================================================================
RQ5_METRICS: tuple[str, ...] = ("hallucination_rate", "abstention_f1", "answerable_accuracy",
                                "lenient_accuracy_answerable", "abstention_rate", "guidance_micro_f1", "assistance")


def rq5_tables(cfg: RunConfig, cache: Any, joined: pd.DataFrame, notes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Sonnet C3 effort low (main run) vs high on ablation_200 (paired)."""
    empty = (pd.DataFrame(), pd.DataFrame(), {})
    if cfg.split != "eval":
        notes.append(f"RQ5 (effort ablation) skipped: it is defined on {cfg.ablation_split} (subset of eval); "
                     f"run with --split eval")
        return empty
    from src.data import load_split

    try:
        ids = set(load_split(cfg.ablation_split))
    except FileNotFoundError:
        notes.append(f"RQ5 skipped: data/splits/{cfg.ablation_split}.json missing")
        return empty
    gold = enrich_gold(joined[joined["question_id"].isin(ids)])
    ctx = Ctx.build(cfg, gold)
    m, c = cfg.ablation_model, cfg.ablation_condition
    syss = {}
    for eff in cfg.ablation_efforts:
        recs = select_records(cache.successes(m, c), cfg.prompt_version, eff, ids)
        if not recs:
            notes.append(f"RQ5 skipped: no {short(m)} {c} records with effort={eff} on {cfg.ablation_split}")
            return empty
        syss[eff] = System(m, c, eff, make_items(gold, recs, c, missing="skip"), recs)
    lo_eff, hi_eff = cfg.ablation_efforts
    qids = intersect(syss.values())
    if not qids:
        notes.append("RQ5 skipped: no item has both efforts")
        return empty
    rows = []
    for eff, s in syss.items():
        a = arrays_for(s, qids, ctx)
        cis = metrics_with_ci(a, RQ5_METRICS, **ctx.boot())
        cross_check(s, qids, "abstain", {k: v.estimate for k, v in cis.items()})
        by = {r["question_id"]: r for r in s.records}
        row: dict[str, Any] = {"model": m, "condition": c, "effort": eff, "n": len(qids),
                               "n_answerable": int(a.ans.sum()), "n_unanswerable": int((~a.ans).sum())}
        for k, v in cis.items():
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = v.estimate, v.low, v.high
        for col, rec_field in (("mean_thinking_tokens", "thinking_tokens"), ("mean_output_tokens", "output_tokens"),
                               ("usd_per_query", "cost_usd")):
            v = mean_with_ci(np.array([float(by[q].get(rec_field) or 0.0) for q in qids]), **ctx.boot())
            row[col], row[f"{col}_lo"], row[f"{col}_hi"] = v.estimate, v.low, v.high
        row["sources"] = "+".join(sorted({str(by[q].get("source")) for q in qids}))
        rows.append(row)
    A = arrays_for(syss[hi_eff], qids, ctx)
    B = arrays_for(syss[lo_eff], qids, ctx)
    diffs = paired_diff(A, B, RQ5_METRICS, **ctx.boot())
    tests = paired_test_rows(syss[hi_eff], syss[lo_eff], "effort", ctx, qids)
    for t in tests:
        t["system_a"], t["system_b"] = f"{short(m)} {COND_SHORT[c]} effort={hi_eff}", f"{short(m)} {COND_SHORT[c]} effort={lo_eff}"
    tests_df = add_holm(pd.DataFrame(tests))
    diff_rows = [{"metric": k, "comparison": f"effort {hi_eff} - effort {lo_eff}", "n": len(qids),
                  "diff": v[0], "diff_lo": v[1], "diff_hi": v[2], "p_boot": v[3]} for k, v in diffs.items()]
    return pd.DataFrame(rows), tests_df, {"diffs": pd.DataFrame(diff_rows), "n": len(qids)}


# =============================================================================================
# Run
# =============================================================================================
@dataclass
class RunResult:
    cfg: RunConfig
    tables: dict[str, pd.DataFrame]
    notes: list[str]
    files: list[Path]
    meta: dict[str, Any]


def build_all(cfg: RunConfig, *, gold: pd.DataFrame, joined: pd.DataFrame, cache: Any,
              model_cfg: Mapping[str, Any] | None, c4_loader: C4Loader | None = load_c4_system,
              notes: list[str] | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, System], Ctx]:
    """Compute every table (no file I/O). Returned ``meta`` holds item-set sizes and the confusion matrices."""
    notes = notes if notes is not None else []
    systems, coverage, sys_notes = load_systems(cfg, gold, cache, model_cfg, c4_loader)
    notes.extend(sys_notes)
    ctx = Ctx.build(cfg, gold)
    t: dict[str, pd.DataFrame] = {"coverage": coverage}
    meta: dict[str, Any] = {"n_split": len(gold),
                            "per_model_n": {m: len(v) for m, v in per_model_sets(systems).items()},
                            "common_n": len(intersect(systems.values())) if systems else 0,
                            "systems": [s.key for s in ordered_systems(systems)]}
    if not systems:
        notes.append("no system has records for this split / prompt version / effort: nothing to analyse")
        return t, meta, systems, ctx
    t["main_table"], t["main_table_common"] = main_tables(systems, ctx, notes)
    t["refusal_policy"] = refusal_policy_table(systems, ctx)
    t["paired_tests"] = paired_tests(systems, ctx, notes)
    t["question_type"] = question_type_table(systems, ctx)
    t["sensitivity_subsets"] = sensitivity_subsets_table(systems, ctx, notes)
    t["guidance_per_class"] = guidance_class_table(systems, ctx)
    t["guidance_confusion"], meta["confusion"] = confusion_tables(systems, ctx)
    t["assistance_sensitivity"], t["assistance_sensitivity_summary"], meta["assistance_n"] = assistance_tables(systems, notes)
    t["cost_latency"] = cost_latency_table(systems, cache, cfg, model_cfg)
    rq5, rq5_tests, rq5_meta = rq5_tables(cfg, cache, joined, notes)
    t["rq5_effort"], t["rq5_tests"] = rq5, rq5_tests
    if rq5_meta:
        t["rq5_diffs"] = rq5_meta["diffs"]
        meta["rq5_n"] = rq5_meta["n"]
    meta["borderline_n"] = int(gold["borderline"].sum())
    meta["borderline_strict_n"] = int(gold["borderline_strict"].sum())
    meta["exif6_n"] = int((gold["exif_orientation"].fillna(0).astype(int) == 6).sum()) \
        if gold["exif_orientation"].notna().any() else None
    return t, meta, systems, ctx


def write_tables(tables: Mapping[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    from analysis.report import MAIN_MD_COLUMNS, md_table

    md_columns = {"main_table": MAIN_MD_COLUMNS, "main_table_common": MAIN_MD_COLUMNS,
                  "refusal_policy": ("refusal_policy",) + MAIN_MD_COLUMNS + ("n_refusals",)}
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    files = []
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        p = tdir / f"{name}.csv"
        df.to_csv(p, index=False, float_format="%.6g", lineterminator="\n")
        files.append(p)
        if name in ("assistance_sensitivity",):  # long grid: CSV only
            continue
        m = tdir / f"{name}.md"
        m.write_text(md_table(df, md_columns.get(name)) + "\n", encoding="utf-8")
        files.append(m)
    return files


def run(cfg: RunConfig, *, cache: Any = None, gold: pd.DataFrame | None = None, joined: pd.DataFrame | None = None,
        model_cfg: Mapping[str, Any] | None = None, c4_loader: C4Loader | None = load_c4_system,
        log: Callable[[str], None] = print) -> RunResult:
    """Compute and write every table, figure, the summary, the error-case list and the notebook."""
    from analysis import errors, figures, report

    notes: list[str] = []
    if cache is None:
        from src.cache import ResponseCache

        cache = ResponseCache()
    if model_cfg is None:
        model_cfg = load_model_config()
    if gold is None:
        gold, joined, gnotes = load_gold(cfg, joined=joined)
        notes.extend(gnotes)
    else:
        gold = enrich_gold(gold) if "qtype_group" not in gold else gold
        joined = gold if joined is None else joined
    out_dir = cfg.resolved_out_dir()
    raw_dir = cfg.resolved_raw_dir()
    log(f"[make_results] {cfg.label()} -> {out_dir}")
    tables, meta, systems, ctx = build_all(cfg, gold=gold, joined=joined, cache=cache, model_cfg=model_cfg,
                                           c4_loader=c4_loader, notes=notes)
    files: list[Path] = []
    if systems:
        err_public, err_counts, raw_path, n_cases = errors.error_analysis(
            systems, ctx, per_model_sets(systems), out_dir / "tables" / "error_categories.csv", raw_dir, cfg)
        tables["error_categories"], tables["error_category_counts"] = err_public, err_counts
        files.append(raw_path)
        meta["n_error_cases"] = n_cases
    files += write_tables(tables, out_dir)
    if cfg.figures and systems:
        files += figures.make_all(tables, meta, cfg, out_dir / "figures", notes)
    summary_path = out_dir / "summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(report.summary_markdown(tables, meta, cfg, notes), encoding="utf-8")
    files.append(summary_path)
    def rel(p: Any) -> Any:
        if not isinstance(p, Path):
            return p
        try:
            return p.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return "<outside repo>"

    info = {"config": {k: rel(v) for k, v in asdict(cfg).items()},
            "tag": cfg.tag, "is_main": cfg.is_main, "out_dir": rel(out_dir), "raw_dir": rel(raw_dir),
            "n_split": meta.get("n_split"), "per_model_n": meta.get("per_model_n"), "common_n": meta.get("common_n"),
            "systems": meta.get("systems"), "rq5_n": meta.get("rq5_n"), "assistance_n": meta.get("assistance_n"),
            "borderline_n": meta.get("borderline_n"), "borderline_strict_n": meta.get("borderline_strict_n"),
            "exif6_n": meta.get("exif6_n"), "incomplete_cells": report.incomplete_cells(tables.get("coverage")),
            "notes": notes, "metrics": METRICS,
            "bootstrap": {"method": "percentile", "n_resamples": cfg.n_resamples, "seed": cfg.seed,
                          "confidence": cfg.confidence}}
    ip = out_dir / "tables" / "run_info.json"
    ip.parent.mkdir(parents=True, exist_ok=True)
    ip.write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")
    files.append(ip)
    return RunResult(cfg, tables, notes, files, meta)
