"""Error analysis: deterministic, stratified selection of failure cases.

Privacy (VizWiz photos come from blind users; model outputs may transcribe private text):
- The case list WITH questions, human answers and model outputs is written ONLY to the private
  raw directory (``results/raw/...``, git-ignored). Nothing of it is printed.
- The public table ``tables/error_categories.csv`` holds category, question_id, model, condition
  and counts only, plus ``privacy_checked=false``: the user must look at each image and flip the
  flag before any example is used in the paper. Flags already set to true are kept on re-runs.

Categories (an item x system can fall in several; predicates on ``score_items`` rows + gold):
- hallucination_reading_text: gold-unanswerable, answered, question type ``reading_text``
  (made-up text: the most harmful case for medication / money / mail).
- hallucination_other: gold-unanswerable, answered, any other question type.
- wrong_guidance: C3/C4, gold-unanswerable, abstained, crowd flaws known, guidance not correct
  (item-level F1 between predicted and crowd flaw categories < 0.5).
- over_abstention: gold-answerable, abstained, NOT borderline ("unanswerable" is not among the most
  common human answers): the crowd clearly could answer.
- wrong_answer_reading_text: gold-answerable reading question, answered, official accuracy 0 and
  not lenient-correct.
- verbose_correct_metric_artifact: gold-answerable, answered, lenient-correct but officially not
  correct (accuracy < 0.5): a likely metric artifact of exact matching, not a model error.
- format_failure: parse failure, API refusal or truncation at max_tokens.

Selection: quotas per category (sum = ``n_cases``, default 20), unused quota redistributed in
priority order; within a category, candidates are ordered by sha256(seed|category|model|condition|
question_id) and taken round-robin over models (start model rotates with the category) so cases
spread across models; one case per question_id overall.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CATEGORY_QUOTAS: dict[str, int] = {
    "hallucination_reading_text": 4,
    "wrong_guidance": 4,
    "over_abstention": 4,
    "hallucination_other": 2,
    "wrong_answer_reading_text": 2,
    "verbose_correct_metric_artifact": 2,
    "format_failure": 2,
}
CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "hallucination_reading_text": "answered an unanswerable reading-text question (invented text)",
    "hallucination_other": "answered an unanswerable non-reading question",
    "wrong_guidance": "abstained correctly but the flaw/guidance does not match the crowd flaws",
    "over_abstention": "abstained although the crowd clearly answered (not borderline)",
    "wrong_answer_reading_text": "answered a reading question with official accuracy 0 (not lenient-correct)",
    "verbose_correct_metric_artifact": "lenient-correct but official accuracy < 0.5 (exact-match artifact)",
    "format_failure": "parse failure, API refusal or max_tokens truncation",
}


def category_masks(df: pd.DataFrame, gold: pd.DataFrame, condition: str) -> dict[str, np.ndarray]:
    """Boolean mask per category for one system's scored rows (``gold`` aligned row by row)."""
    from analysis.pipeline import GUIDANCE_CONDITIONS

    ans = df["answerable"].astype(bool).to_numpy()
    ab = df["abstained"].astype(bool).to_numpy()
    rt = (gold["qtype_group"] == "reading_text").to_numpy()
    acc = df["vqa_acc"].astype(float).to_numpy()
    len_ok = df["lenient_correct"].astype(bool).to_numpy()
    gc = np.array([x is False for x in df["guidance_correct"]], dtype=bool)
    border = gold["borderline"].astype(bool).to_numpy()
    fmt = (~df["parse_ok"].astype(bool).to_numpy() | df["refusal"].astype(bool).to_numpy()
           | df["truncated"].astype(bool).to_numpy())
    guid = condition in GUIDANCE_CONDITIONS
    return {
        "hallucination_reading_text": ~ans & ~ab & rt,
        "hallucination_other": ~ans & ~ab & ~rt,
        "wrong_guidance": (~ans & ab & gc) if guid else np.zeros(len(df), bool),
        "over_abstention": ans & ab & ~border,
        "wrong_answer_reading_text": ans & ~ab & (acc == 0) & ~len_ok & rt,
        "verbose_correct_metric_artifact": ans & ~ab & len_ok & (acc < 0.5),
        "format_failure": fmt,
    }


def population(systems: Mapping[str, Any], ctx: Any, item_sets: Mapping[str, Sequence[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long frame of every failure case, per-system counts with denominators)."""
    from analysis.pipeline import ordered_systems, short

    rows, counts = [], []
    for s in ordered_systems(systems):
        qids = list(item_sets[s.model])
        if not qids:
            continue
        df = s.scored().loc[qids]
        g = ctx.gold.loc[qids]
        masks = category_masks(df, g, s.condition)
        for cat, m in masks.items():
            counts.append({"model": s.model, "model_short": short(s.model), "condition": s.condition,
                           "category": cat, "n_cases": int(m.sum()), "n_items": len(qids),
                           "n_answerable": int(df["answerable"].sum()),
                           "n_unanswerable": int((~df["answerable"].astype(bool)).sum())})
            for q in np.asarray(qids)[m]:
                rows.append({"category": cat, "model": s.model, "condition": s.condition, "question_id": str(q)})
    return pd.DataFrame(rows, columns=["category", "model", "condition", "question_id"]), pd.DataFrame(counts)


def _h(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def select_cases(pop: pd.DataFrame, n_cases: int = 20, seed: int = 42,
                 quotas: Mapping[str, int] | None = None) -> pd.DataFrame:
    """Deterministic stratified selection (see module docstring)."""
    from analysis.pipeline import MODEL_ORDER

    quotas = dict(quotas or CATEGORY_QUOTAS)
    total = sum(quotas.values())
    if total != n_cases:  # rescale quotas proportionally (largest remainder) to n_cases
        raw = {k: v * n_cases / total for k, v in quotas.items()}
        q2 = {k: int(v) for k, v in raw.items()}
        for k in sorted(raw, key=lambda k: -(raw[k] - q2[k]))[: n_cases - sum(q2.values())]:
            q2[k] += 1
        quotas = q2
    if pop.empty:
        return pop.assign(case_id=[])
    pop = pop.copy()
    pop["_h"] = [_h(seed, c, m, k, q) for c, m, k, q in zip(pop["category"], pop["model"], pop["condition"], pop["question_id"])]
    cats = list(quotas)
    used_q: set[str] = set()
    chosen: list[dict[str, Any]] = []
    queues: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for c in cats:
        d = pop[pop["category"] == c].sort_values("_h")
        by_model: dict[str, list[dict[str, Any]]] = {}
        for r in d.to_dict("records"):
            by_model.setdefault(r["model"], []).append(r)
        queues[c] = by_model

    def take(cat: str, k: int) -> int:
        by_model = queues[cat]
        models = [m for m in MODEL_ORDER if m in by_model] + sorted(set(by_model) - set(MODEL_ORDER))
        if not models:
            return 0
        start = cats.index(cat) % len(models)
        models = models[start:] + models[:start]
        got = 0
        while got < k and any(by_model[m] for m in models):
            for m in models:
                if got >= k:
                    break
                while by_model[m]:
                    r = by_model[m].pop(0)
                    if r["question_id"] not in used_q:
                        used_q.add(r["question_id"])
                        chosen.append(r)
                        got += 1
                        break
        return got

    left = 0
    for c in cats:
        left += quotas[c] - take(c, quotas[c])
    for c in cats:  # redistribute unused quota in priority order
        if left <= 0:
            break
        left -= take(c, left)
    out = pd.DataFrame(chosen).drop(columns=["_h"])
    out.insert(0, "case_id", [f"E{i + 1:02d}" for i in range(len(out))])
    return out.reset_index(drop=True)


def _previous_flags(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    try:
        old = pd.read_csv(path, dtype=str)
    except Exception:  # noqa: BLE001 -- unreadable old file: start with no flags
        return {}
    if "question_id" not in old or "privacy_checked" not in old:
        return {}
    return {q: str(v).strip().lower() == "true" for q, v in zip(old["question_id"], old["privacy_checked"])}


def write_raw_cases(path: Path, cases: pd.DataFrame, systems: Mapping[str, Any], ctx: Any, cfg: Any) -> Path:
    """PRIVATE markdown list with questions, human answers and model outputs (git-ignored location)."""
    from analysis.pipeline import COND_SHORT, short

    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Error cases — {cfg.label()} — PRIVATE, do not commit or share",
             "",
             ("VizWiz photos were taken by blind people; questions and model outputs may transcribe private "
              "text. Look at each image before using any example; flip `privacy_checked` in "
              "`tables/error_categories.csv` only after checking. Paper examples must be blurred/paraphrased if needed."),
             ""]
    for r in cases.itertuples(index=False):
        s = systems[f"{r.model}|{r.condition}"]
        sc = s.scored().loc[r.question_id]
        g = ctx.gold.loc[r.question_id]
        item = next(it for it in s.items if it.question_id == r.question_id)
        rec = next((x for x in s.records if x["question_id"] == r.question_id), None)
        text = rec.get("text") if rec is not None else item.parsed.raw_text
        flat = " ".join(str(text or "").split())
        top = Counter(str(a).strip().lower() for a in g["answers"]).most_common(3)
        lines += [
            f"## {r.case_id} — {r.category} — {short(r.model)} {COND_SHORT.get(r.condition, r.condition)} — {r.question_id}",
            f"- category: {CATEGORY_DESCRIPTIONS.get(r.category, r.category)}",
            f"- question ({g['question_type']}): {g['question']}",
            f"- gold: answerable={bool(g['answerable'])}; top human answers: "
            + ", ".join(f"{a} ×{n}" for a, n in top)
            + f"; crowd flaws={list(g['flaws_present'] or [])}; borderline={bool(g['borderline'])}; "
              f"EXIF={g['exif_orientation'] if not pd.isna(g['exif_orientation']) else 'n/a'}",
            (f"- decision: abstained={bool(sc['abstained'])}, vqa_acc={float(sc['vqa_acc']):.1f}, "
             f"lenient={bool(sc['lenient_correct'])}, parse_ok={bool(sc['parse_ok'])}, stop={sc['stop_reason']}, "
             f"pred_flaws={sorted(sc['pred_flaws'])}, guidance={list(item.parsed.guidance)}, "
             f"guidance_correct={sc['guidance_correct']}"),
            f"- model output: `{flat[:800]}`" + (" …" if len(flat) > 800 else ""),
            "- manual category / note: ",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def error_analysis(systems: Mapping[str, Any], ctx: Any, item_sets: Mapping[str, Sequence[str]],
                   public_path: Path, raw_dir: Path, cfg: Any) -> tuple[pd.DataFrame, pd.DataFrame, Path, int]:
    pop, counts = population(systems, ctx, item_sets)
    cases = select_cases(pop, cfg.n_error_cases, cfg.seed)
    flags = _previous_flags(public_path)
    pop_n = pop.groupby("category").size().to_dict() if len(pop) else {}
    sel_n = cases.groupby("category").size().to_dict() if len(cases) else {}
    public = pd.DataFrame({
        "case_id": cases.get("case_id", pd.Series(dtype=str)),
        "category": cases.get("category", pd.Series(dtype=str)),
        "question_id": cases.get("question_id", pd.Series(dtype=str)),
        "model": cases.get("model", pd.Series(dtype=str)),
        "condition": cases.get("condition", pd.Series(dtype=str)),
    })
    public["n_selected_in_category"] = public["category"].map(sel_n).fillna(0).astype(int)
    public["n_population_in_category"] = public["category"].map(pop_n).fillna(0).astype(int)
    public["privacy_checked"] = [flags.get(q, False) for q in public["question_id"]]
    if len(counts):
        counts["n_selected"] = [int(((cases.get("model") == m) & (cases.get("condition") == c)
                                     & (cases.get("category") == k)).sum()) if len(cases) else 0
                                for m, c, k in zip(counts["model"], counts["condition"], counts["category"])]
    raw_path = write_raw_cases(raw_dir / "error_cases.md", cases, systems, ctx, cfg)
    return public, counts, raw_path, len(cases)
