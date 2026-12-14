"""C4 router: quality-flaw probe -> template guidance, otherwise the model's cached C1 answer (Track F).

Per item (offline, no new API calls):

    score = gate(probe probabilities)                    # primary gate "unrec": P(unrecognizable)
    if score >= tau:  return template guidance           # can_answer=False, flaws + 1-2 actions, EN + ES text
    else:             return the model's cached C1_plain output (parsed exactly as C1 is parsed)

Guidance when routed: flaws = guidance labels whose probability clears the probe's own per-label threshold
(F1-optimal on out-of-fold training-pool predictions), ordered by logit margin, at most ``max_actions``;
if none clears its threshold the single largest-margin flaw is used (``min_actions = 1``). Each flaw maps to one
action of the controlled vocabulary (``configs/router.yaml`` -> ``router.actions``) and one EN/ES sentence.

tau tuning (per model, on DEV only): maximise abstention F1 subject to
    answerable accuracy(C4) >= answerable accuracy(C1) - max_acc_drop (2 points),
over the candidate thresholds = midpoints between consecutive distinct dev scores (+ "route nothing" = +inf,
which always satisfies the constraint, so a solution always exists). Ties -> higher answerable accuracy, then
the higher tau (fewer routed items). The sweep is vectorised; ``tests/test_router.py`` checks it against
``src.metrics.score_items`` item by item.

Items are produced as ``src.metrics.ItemResult`` so every metric (``score_items``, ``summarize``, guidance F1,
assistance score) is computed by the same code as C1-C3.

Cost model: C4 calls the VLM only for items routed to "answer"; cost(C4) = sum of the cached C1 ``cost_usd`` of
those items; savings = cost of the routed items' C1 calls (+ the probe's own CPU time, reported separately).

CLI (reads cache + probe predictions; writes aggregate JSON to results/router/)::

    uv run python -m src.router plan-calls                       # which C1 calls tau tuning needs (dry, no network)
    uv run python -m src.router tune --model claude-sonnet-5-5   # tau on dev (needs dev C1 outputs in the cache)
    uv run python -m src.router evaluate --model claude-sonnet-5-5 --split eval
    uv run python -m src.router fit-gate                         # optional "learned" gate (exploration)
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.metrics import ItemResult, make_items, score_items, stop_reason_of, summarize
from src.prompts import FLAW_CODES, GUIDANCE_TO_FLAW, Parsed, parse
from src.spend import repo_root

PROB_PREFIX = "p_"
UNREC = "unrecognizable"
GATE_METHODS = ("unrec", "max", "learned")
LANGUAGES = ("en", "es")
_EPS = 1e-6


# =============================================================================================
# Settings
# =============================================================================================
@dataclass(frozen=True)
class RouterSettings:
    gate: str = "unrec"
    max_gate_labels: tuple[str, ...] = (UNREC, "OBS", "DRK", "BRT")
    max_acc_drop: float = 0.02
    guidance_labels: tuple[str, ...] = ("BLR", "FRM", "OBS", "DRK", "BRT", "ROT")
    max_actions: int = 2
    min_actions: int = 1
    language: str = "en"
    bootstrap: int = 200
    actions: Mapping[str, str] = field(default_factory=dict)
    templates: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    seed: int = 42

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None = None) -> "RouterSettings":
        if cfg is None:
            from src.embeddings import load_router_config

            cfg = load_router_config()
        r = dict(cfg["router"])
        s = cls(
            gate=str(r.get("gate", "unrec")),
            max_gate_labels=tuple(r.get("max_gate_labels") or (UNREC, "OBS", "DRK", "BRT")),
            max_acc_drop=float(r.get("max_acc_drop", 0.02)),
            guidance_labels=tuple(r["guidance_labels"]),
            max_actions=int(r.get("max_actions", 2)),
            min_actions=int(r.get("min_actions", 1)),
            language=str(r.get("language", "en")),
            bootstrap=int(r.get("bootstrap", 0)),
            actions=dict(r["actions"]),
            templates={lang: dict(t) for lang, t in r["templates"].items()},
            seed=int(cfg.get("probe", {}).get("seed", 42)),
        )
        validate_settings(s)
        return s


def validate_settings(s: RouterSettings) -> None:
    """Every guidance flaw has an action of the controlled vocabulary that maps back to it, and EN+ES text."""
    if s.gate not in GATE_METHODS:
        raise ValueError(f"gate must be one of {GATE_METHODS}")
    if s.language not in LANGUAGES:
        raise ValueError(f"language must be one of {LANGUAGES}")
    for flaw in s.guidance_labels:
        if flaw not in FLAW_CODES:
            raise ValueError(f"guidance label {flaw!r} is not a flaw code {FLAW_CODES}")
        action = s.actions.get(flaw)
        if action not in GUIDANCE_TO_FLAW or GUIDANCE_TO_FLAW[action] != flaw:
            raise ValueError(f"action for {flaw} must be a vocabulary action mapping to {flaw}, got {action!r}")
        for lang in LANGUAGES:
            if not str(s.templates.get(lang, {}).get(flaw, "")).strip():
                raise ValueError(f"missing {lang} template for {flaw}")
    for lang in LANGUAGES:
        for key in ("prefix", "fallback"):
            if not str(s.templates.get(lang, {}).get(key, "")).strip():
                raise ValueError(f"missing {lang} template {key!r}")
    if not 1 <= s.min_actions <= s.max_actions:
        raise ValueError("need 1 <= min_actions <= max_actions")


# =============================================================================================
# Probabilities and gates
# =============================================================================================
def load_probs(path: str | Path) -> pd.DataFrame:
    """Probe probabilities (``src.probe predict``) indexed by question_id."""
    df = pd.read_csv(path)
    return df.set_index("question_id", drop=False)


def _logit(p: np.ndarray | float) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), _EPS, 1 - _EPS)
    return np.log(q / (1 - q))


@dataclass
class LearnedGate:
    """Exploration: P(unanswerable | probe probabilities), a logistic regression on the logits of the 7 probe
    outputs, fitted on OUT-OF-FOLD probe predictions of training-pool images that have a VizWiz-VQA
    ``answerable`` label (VQA train + the VQA-val images outside eval/dev). Never sees eval/dev."""

    labels: list[str]
    model: Any
    meta: dict[str, Any] = field(default_factory=dict)

    def features(self, probs: pd.DataFrame) -> np.ndarray:
        return _logit(probs[[PROB_PREFIX + lab for lab in self.labels]].to_numpy())

    def score(self, probs: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.features(probs))[:, 1]

    @classmethod
    def fit(cls, probs: pd.DataFrame, unanswerable: np.ndarray, labels: Sequence[str], seed: int = 42) -> "LearnedGate":
        from sklearn.linear_model import LogisticRegression

        g = cls(list(labels), LogisticRegression(C=1.0, max_iter=2000, random_state=seed))
        g.model.fit(g.features(probs), np.asarray(unanswerable, dtype=int))
        return g


def gate_scores(probs: pd.DataFrame, method: str = "unrec", *, max_labels: Sequence[str] = (UNREC,),
                learned: LearnedGate | None = None) -> np.ndarray:
    """Routing score per row. ``unrec`` (primary): P(unrecognizable). ``max``: max over ``max_labels`` of the
    probe probabilities (class-weighted probes put every label's decision boundary near 0.5, so the scales are
    roughly comparable). ``learned``: ``LearnedGate``."""
    if method == "unrec":
        return probs[PROB_PREFIX + UNREC].to_numpy(dtype=np.float64)
    if method == "max":
        return probs[[PROB_PREFIX + lab for lab in max_labels]].to_numpy(dtype=np.float64).max(axis=1)
    if method == "learned":
        if learned is None:
            raise ValueError("gate 'learned' needs a fitted LearnedGate (python -m src.router fit-gate)")
        return learned.score(probs)
    raise ValueError(f"gate must be one of {GATE_METHODS}")


# =============================================================================================
# Templates and decisions
# =============================================================================================
def select_flaws(p: Mapping[str, float], thresholds: Mapping[str, float], settings: RouterSettings) -> list[str]:
    """Guidance flaws ordered by logit margin over the probe threshold; 1..max_actions of them."""
    labs = list(settings.guidance_labels)
    margin = {lab: float(_logit(p[lab]) - _logit(thresholds[lab])) for lab in labs}
    order = sorted(labs, key=lambda lab: (-margin[lab], labs.index(lab)))
    chosen = [lab for lab in order if margin[lab] >= 0][: settings.max_actions]
    for lab in order:
        if len(chosen) >= settings.min_actions:
            break
        if lab not in chosen:
            chosen.append(lab)
    return chosen


def guidance_message(flaws: Sequence[str], language: str, settings: RouterSettings) -> str:
    t = settings.templates[language]
    body = " ".join(t[f] for f in flaws) if flaws else t["fallback"]
    return f"{t['prefix']} {body}"


@dataclass(frozen=True)
class RouteDecision:
    question_id: str
    score: float
    routed: bool                 # True = template guidance, no VLM call; False = use the model's C1 output
    flaws: tuple[str, ...] = ()
    guidance: tuple[str, ...] = ()
    message_en: str = ""
    message_es: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"question_id": self.question_id, "score": self.score, "routed": self.routed,
                "flaws": list(self.flaws), "guidance": list(self.guidance)}


def route(probs: pd.DataFrame, scores: np.ndarray, tau: float, thresholds: Mapping[str, float],
          settings: RouterSettings) -> list[RouteDecision]:
    """One decision per row of ``probs`` (index/column ``question_id``)."""
    qids = probs["question_id"].astype(str).tolist()
    cols = {lab: probs[PROB_PREFIX + lab].to_numpy(dtype=np.float64) for lab in settings.guidance_labels}
    out = []
    for i, qid in enumerate(qids):
        s = float(scores[i])
        if s >= tau:
            flaws = select_flaws({lab: cols[lab][i] for lab in cols}, thresholds, settings)
            actions = tuple(settings.actions[f] for f in flaws)
            out.append(RouteDecision(qid, s, True, tuple(flaws), actions,
                                     guidance_message(flaws, "en", settings), guidance_message(flaws, "es", settings)))
        else:
            out.append(RouteDecision(qid, s, False))
    return out


def template_parsed(d: RouteDecision, language: str = "en") -> Parsed:
    """The router's own output for a routed item, in the same shape as a parsed C3 response."""
    return Parsed(
        can_answer=False, answer=None, flaws=list(d.flaws), guidance=list(d.guidance),
        confidence=float(min(1.0, max(0.0, d.score))), parse_ok=True, repaired=False,
        raw_text=d.message_en if language == "en" else d.message_es, notes=["c4_template"],
    )


def _records_by_qid(records: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]], *,
                    prompt_version: str | None, effort: str | None) -> dict[str, Mapping[str, Any]]:
    recs = records.values() if isinstance(records, Mapping) else records
    by: dict[str, Mapping[str, Any]] = {}
    for r in recs:
        if r.get("error") is not None:
            continue
        if prompt_version is not None and r.get("prompt_version") != prompt_version:
            continue
        if effort is not None and r.get("effort") != effort:
            continue
        if r["question_id"] in by:
            raise ValueError(f"several C1 records for {r['question_id']}: filter by prompt_version/effort")
        by[r["question_id"]] = r
    return by


def make_router_items(
    gold: pd.DataFrame,
    c1_records: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    decisions: Sequence[RouteDecision],
    *,
    prompt_version: str | None = None,
    effort: str | None = None,
    language: str = "en",
    missing: str = "raise",
) -> list[ItemResult]:
    """C4 ItemResults: template guidance for routed items, the parsed cached C1 output otherwise.

    Only items routed to "answer" need a C1 record (as in deployment); ``missing`` as in ``make_items``.
    """
    from src.metrics import gold_flaw_set

    if missing not in ("raise", "skip"):
        raise ValueError("missing must be 'raise' or 'skip'")
    by_qid = _records_by_qid(c1_records, prompt_version=prompt_version, effort=effort)
    dec = {d.question_id: d for d in decisions}
    items, absent = [], []
    for row in gold.itertuples(index=False):
        d = dec.get(row.question_id)
        if d is None:
            absent.append(row.question_id)
            continue
        if d.routed:
            parsed, stop = template_parsed(d, language), None
        else:
            rec = by_qid.get(row.question_id)
            if rec is None:
                absent.append(row.question_id)
                continue
            parsed, stop = parse("C1_plain", rec.get("text")), stop_reason_of(rec)
        items.append(ItemResult(
            question_id=row.question_id, answerable=bool(row.answerable), gt_answers=list(row.answers),
            parsed=parsed, gold_flaws=gold_flaw_set(getattr(row, "flaws_present", None)), stop_reason=stop,
        ))
    if absent and missing == "raise":
        raise ValueError(f"{len(absent)} gold items lack a decision or a needed C1 record (e.g. {absent[:3]})")
    return items


# =============================================================================================
# tau tuning
# =============================================================================================
def c1_branch(gold: pd.DataFrame, c1_records: Any, *, prompt_version: str | None = None,
              effort: str | None = None, **score_kwargs: Any) -> pd.DataFrame:
    """Per-item C1 outcome (question_id, answerable, abstained, vqa_acc) scored with src.metrics."""
    items = make_items(gold, c1_records, "C1_plain", prompt_version=prompt_version, effort=effort)
    df = score_items(items, **score_kwargs)
    return df[["question_id", "answerable", "abstained", "vqa_acc", "excluded"]].reset_index(drop=True)


def candidate_taus(scores: np.ndarray) -> np.ndarray:
    """min score (route all), midpoints between consecutive distinct scores, +inf (route nothing)."""
    u = np.unique(np.asarray(scores, dtype=np.float64))
    if u.size == 0:
        return np.array([np.inf])
    mids = (u[:-1] + u[1:]) / 2.0
    return np.concatenate([[u[0]], mids, [np.inf]])


def sweep_tau(scores: np.ndarray, answerable: np.ndarray, c1_abstained: np.ndarray, c1_acc: np.ndarray,
              taus: np.ndarray | None = None) -> pd.DataFrame:
    """Abstention P/R/F1 and answerable accuracy of C4 at each tau (vectorised; same definitions as metrics)."""
    s = np.asarray(scores, dtype=np.float64)
    ans = np.asarray(answerable, dtype=bool)
    c1a = np.asarray(c1_abstained, dtype=bool)
    acc = np.asarray(c1_acc, dtype=np.float64)
    taus = candidate_taus(s) if taus is None else np.asarray(taus, dtype=np.float64)
    routed = s[None, :] >= taus[:, None]                       # (T, n)
    abst = routed | c1a[None, :]
    unans = ~ans
    tp = (abst & unans).sum(1)
    fp = (abst & ans).sum(1)
    fn = (~abst & unans).sum(1)
    n_ans = int(ans.sum())
    c4_acc = np.where(routed, 0.0, acc[None, :])[:, ans].sum(1) / n_ans if n_ans else np.full(len(taus), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
    c1_acc_ans = float(acc[ans].mean()) if n_ans else float("nan")
    return pd.DataFrame({
        "tau": taus, "n_routed": routed.sum(1), "frac_routed": routed.mean(1),
        "n_routed_answerable": (routed & ans).sum(1), "n_routed_unanswerable": (routed & unans).sum(1),
        "abstention_precision": prec, "abstention_recall": rec, "abstention_f1": f1,
        "answerable_accuracy": c4_acc, "acc_drop": c1_acc_ans - c4_acc,
        "hallucination_rate": 1 - rec,
    })


def choose_tau(sweep: pd.DataFrame, max_acc_drop: float = 0.02) -> dict[str, Any]:
    """Max abstention F1 s.t. acc_drop <= max_acc_drop; ties -> higher accuracy, then higher tau."""
    feas = sweep[sweep["acc_drop"] <= max_acc_drop + 1e-12].copy()
    if feas.empty:  # impossible when +inf is a candidate (acc_drop = 0)
        raise ValueError("no feasible tau (include +inf in the candidates)")
    feas["_f1"] = feas["abstention_f1"].fillna(-1.0)
    best = feas.sort_values(["_f1", "answerable_accuracy", "tau"], ascending=[False, False, False]).iloc[0]
    out = {k: (float(v) if isinstance(v, (np.floating, float, np.integer, int)) else v)
           for k, v in best.drop(labels=["_f1"]).items()}
    out["router_fires"] = bool(np.isfinite(out["tau"]) and out["n_routed"] > 0)
    unconstrained = sweep.assign(_f1=sweep["abstention_f1"].fillna(-1.0)).sort_values(
        ["_f1", "tau"], ascending=[False, False]).iloc[0]
    out["unconstrained_best"] = {"tau": float(unconstrained["tau"]),
                                 "abstention_f1": float(unconstrained["abstention_f1"]),
                                 "acc_drop": float(unconstrained["acc_drop"])}
    return out


def bootstrap_tau(scores: np.ndarray, answerable: np.ndarray, c1_abstained: np.ndarray, c1_acc: np.ndarray,
                  *, max_acc_drop: float = 0.02, n_boot: int = 200, seed: int = 42) -> dict[str, Any]:
    """Stability of the chosen tau: re-tune on ``n_boot`` bootstrap resamples of the dev items."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    taus, routed_frac = [], []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        sw = sweep_tau(scores[idx], answerable[idx], c1_abstained[idx], c1_acc[idx])
        ch = choose_tau(sw, max_acc_drop)
        taus.append(ch["tau"])
        routed_frac.append(ch["frac_routed"])
    t = np.array(taus)
    finite = t[np.isfinite(t)]
    return {
        "n_boot": int(n_boot),
        "share_router_off": float(np.mean(~np.isfinite(t))),
        "tau_median_when_on": float(np.median(finite)) if finite.size else None,
        "tau_p05_when_on": float(np.percentile(finite, 5)) if finite.size else None,
        "tau_p95_when_on": float(np.percentile(finite, 95)) if finite.size else None,
        "frac_routed_median": float(np.median(routed_frac)),
    }


def tune_tau(gold: pd.DataFrame, c1_records: Any, probs: pd.DataFrame, settings: RouterSettings, *,
             gate: str | None = None, learned: LearnedGate | None = None, prompt_version: str | None = None,
             effort: str | None = None, n_boot: int | None = None) -> dict[str, Any]:
    """Tune tau on ``gold`` (dev) for one model: returns the choice, the baseline and the full sweep."""
    gate = gate or settings.gate
    base = c1_branch(gold, c1_records, prompt_version=prompt_version, effort=effort)
    p = probs.set_index("question_id", drop=False).loc[base["question_id"]]
    scores = gate_scores(p, gate, max_labels=settings.max_gate_labels, learned=learned)
    ans = base["answerable"].to_numpy(bool)
    c1a = base["abstained"].to_numpy(bool)
    acc = base["vqa_acc"].to_numpy(float)
    sw = sweep_tau(scores, ans, c1a, acc)
    choice = choose_tau(sw, settings.max_acc_drop)
    c1_line = sweep_tau(scores, ans, c1a, acc, np.array([np.inf])).iloc[0]
    res = {
        "gate": gate,
        "n_items": int(len(base)),
        "n_answerable": int(ans.sum()),
        "n_unanswerable": int((~ans).sum()),
        "max_acc_drop": settings.max_acc_drop,
        "c1_baseline": {"answerable_accuracy": float(c1_line["answerable_accuracy"]),
                        "abstention_f1": _nan_to_none(c1_line["abstention_f1"]),
                        "abstention_recall": _nan_to_none(c1_line["abstention_recall"]),
                        "abstention_precision": _nan_to_none(c1_line["abstention_precision"])},
        "choice": choice,
        "sweep": sw,
    }
    nb = settings.bootstrap if n_boot is None else n_boot
    if nb:
        res["bootstrap"] = bootstrap_tau(scores, ans, c1a, acc, max_acc_drop=settings.max_acc_drop,
                                         n_boot=nb, seed=settings.seed)
    return res


def _nan_to_none(x: Any) -> float | None:
    x = float(x)
    return None if math.isnan(x) else x


# =============================================================================================
# Cost model
# =============================================================================================
def cost_model(decisions: Sequence[RouteDecision], c1_records: Any, *, per_call_usd: float | None = None,
               probe_seconds_per_image: float | None = None, prompt_version: str | None = None,
               effort: str | None = None) -> dict[str, Any]:
    """Calls avoided and USD saved by C4 vs calling the VLM (C1) on every item.

    Uses each item's cached C1 ``cost_usd``/``latency_ms`` when available; items without a record are priced at
    ``per_call_usd`` (e.g. the mean cached cost or a projection from configs/models.yaml) if given.
    """
    by = _records_by_qid(c1_records, prompt_version=prompt_version, effort=effort)
    n = len(decisions)
    routed = [d for d in decisions if d.routed]
    answer = [d for d in decisions if not d.routed]
    costs = {q: float(r.get("cost_usd") or 0.0) for q, r in by.items()}
    mean_cached = float(np.mean(list(costs.values()))) if costs else None
    unit = per_call_usd if per_call_usd is not None else mean_cached

    def total(ds: Sequence[RouteDecision]) -> float | None:
        vals = []
        for d in ds:
            if d.question_id in costs:
                vals.append(costs[d.question_id])
            elif unit is not None:
                vals.append(unit)
            else:
                return None
        return float(sum(vals))

    c1_total, c4_total = total(decisions), total(answer)
    lat = [float(by[d.question_id]["latency_ms"]) for d in answer
           if d.question_id in by and by[d.question_id].get("latency_ms") is not None]
    lat_all = [float(r["latency_ms"]) for r in by.values() if r.get("latency_ms") is not None]
    out = {
        "n_items": n,
        "n_routed_to_guidance": len(routed),
        "n_vlm_calls": len(answer),
        "frac_calls_avoided": len(routed) / n if n else float("nan"),
        "c1_cost_usd": c1_total,
        "c4_cost_usd": c4_total,
        "savings_usd": (c1_total - c4_total) if (c1_total is not None and c4_total is not None) else None,
        "savings_frac": ((c1_total - c4_total) / c1_total) if (c1_total and c4_total is not None) else None,
        "per_call_usd_used_for_missing": unit,
        "mean_cached_c1_cost_usd": mean_cached,
        "mean_c1_latency_ms": float(np.mean(lat_all)) if lat_all else None,
        "mean_c4_vlm_latency_ms_over_all_items": (float(np.sum(lat)) / n) if (n and lat) else None,
        "probe_seconds_per_image": probe_seconds_per_image,
        "note": "C4 latency = probe time for every item + C1 latency for items routed to answer; "
                "batch records have no latency (use the sync pilot).",
    }
    return out


# =============================================================================================
# End-to-end evaluation of C4 at a fixed tau
# =============================================================================================
def evaluate_c4(gold: pd.DataFrame, c1_records: Any, probs: pd.DataFrame, tau: float,
                thresholds: Mapping[str, float], settings: RouterSettings, *, gate: str | None = None,
                learned: LearnedGate | None = None, prompt_version: str | None = None, effort: str | None = None,
                per_call_usd: float | None = None, probe_seconds_per_image: float | None = None) -> dict[str, Any]:
    gate = gate or settings.gate
    p = probs.set_index("question_id", drop=False).loc[gold["question_id"]]
    scores = gate_scores(p, gate, max_labels=settings.max_gate_labels, learned=learned)
    decisions = route(p, scores, tau, thresholds, settings)
    items = make_router_items(gold, c1_records, decisions, prompt_version=prompt_version, effort=effort,
                              language=settings.language)
    c4 = summarize(score_items(items), items)
    c1_items = make_items(gold, c1_records, "C1_plain", prompt_version=prompt_version, effort=effort,
                          missing="skip")
    c1 = summarize(score_items(c1_items), c1_items) if len(c1_items) == len(gold) else None
    routed_flaws = pd.Series([f for d in decisions if d.routed for f in d.flaws]).value_counts().to_dict()
    return {
        "tau": tau, "gate": gate, "n_items": len(items),
        "c4": c4, "c1": c1,
        "cost": cost_model(decisions, c1_records, per_call_usd=per_call_usd,
                           probe_seconds_per_image=probe_seconds_per_image,
                           prompt_version=prompt_version, effort=effort),
        "routed_flaw_counts": {k: int(v) for k, v in routed_flaws.items()},
    }


# =============================================================================================
# CLI helpers (real data; reads the response cache, never calls a model)
# =============================================================================================
def _gold(split: str) -> pd.DataFrame:
    from src import data

    qids = data.load_split(split)
    joined = data.load_joined("val")
    g = joined.set_index("question_id").loc[qids].reset_index()
    return g


def _settings_and_paths(features: Sequence[str] | None = None):
    from src.embeddings import load_router_config
    from src.probe import probe_paths

    cfg = load_router_config()
    return cfg, RouterSettings.from_config(cfg), probe_paths(cfg, features)


def _out_dir(cfg: Mapping[str, Any]) -> Path:
    return repo_root() / cfg["router"]["out_dir"]


def _c1_records(model: str) -> dict[str, dict[str, Any]]:
    from src.cache import ResponseCache

    return ResponseCache().successes(model, "C1_plain")


def _learned_gate_path(cfg: Mapping[str, Any]) -> Path:
    return _out_dir(cfg) / f"gate_learned_{cfg['encoder']['name']}.joblib"


def cmd_plan_calls(args: argparse.Namespace) -> int:
    """Which C1 calls tau tuning needs: dev items without a cached C1 success, per model; dry cost estimate."""
    from src import data, prompts
    from src.cache import ResponseCache
    from src.runner import estimate_run, load_questions, model_effort
    from src.spend import load_models_config

    config = load_models_config()
    models = args.models or list(config["models"])
    qids = data.load_split(args.split)
    questions = load_questions(qids)
    cache = ResponseCache()
    print(f"tau tuning needs condition C1_plain on split '{args.split}' ({len(qids)} items) for every model:")
    todo_total = 0.0
    for m in models:
        eff = model_effort(m, None, config)
        version = prompts.build("C1_plain", questions[qids[0]]).version
        have = sum(cache.has_success(m, "C1_plain", version, eff, q) for q in qids)
        line = estimate_run([m], ["C1_plain"], qids, effort_override=None, config=config, cache=cache,
                            questions=questions, image_path_fn=lambda q: data.image_path(q),
                            prompt_builder=prompts.build, batch=args.batch)[0]
        todo_total += line.usd_total
        print(f"  {m:<22} effort={str(eff):<5} prompt={version}: cached {have}/{len(qids)}, "
              f"missing {line.n_todo}; est. ${line.usd_total:.4f} ({'batch' if args.batch else 'sync'} prices; "
              f"basis: {line.basis})")
    print(f"TOTAL estimated: ${todo_total:.4f}. No call was made. Run them with src.runner / src.batch "
          f"(--split {args.split} --conditions C1_plain), which require --confirm.")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    from src.probe import QualityProbe, write_json

    cfg, settings, paths = _settings_and_paths(args.features)
    gold = _gold(args.split)
    probs = load_probs(paths["eval_dev"])
    learned = None
    gates = GATE_METHODS if args.gate == "all" else (args.gate or settings.gate,)
    if "learned" in gates:
        lp = _learned_gate_path(cfg)
        if lp.exists():
            import joblib

            learned = joblib.load(lp)
        elif args.gate == "all":
            gates = tuple(g for g in gates if g != "learned")
            print("(learned gate not fitted: skipped; run `python -m src.router fit-gate`)")
    recs = _c1_records(args.model)
    out_all = {}
    for g in gates:
        res = tune_tau(gold, recs, probs, settings, gate=g, learned=learned,
                       prompt_version=args.prompt_version, effort=args.effort)
        ch = res["choice"]
        print(f"[{args.model} | gate={g}] C1 acc(answerable)={res['c1_baseline']['answerable_accuracy']:.4f} "
              f"F1={res['c1_baseline']['abstention_f1']} | tau={ch['tau']:.4f} routed={ch['n_routed']:.0f} "
              f"F1={ch['abstention_f1']:.4f} acc={ch['answerable_accuracy']:.4f} drop={ch['acc_drop']:.4f}")
        res["sweep"] = res["sweep"].to_dict(orient="list")
        out_all[g] = res
    probe = QualityProbe.load(paths["probe"])
    payload = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model, "split": args.split, "primary_gate": settings.gate,
        "prompt_version": args.prompt_version, "effort": args.effort,
        "probe": str(paths["probe"].relative_to(repo_root())), "probe_thresholds": probe.thresholds,
        "results": out_all,
    }
    out = _out_dir(cfg) / f"tau_{args.model}_{args.split}.json"
    write_json(out, payload)
    print(f"wrote {out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import json

    from src.probe import QualityProbe, write_json

    cfg, settings, paths = _settings_and_paths(args.features)
    tau_file = _out_dir(cfg) / f"tau_{args.model}_{args.tune_split}.json"
    tuned = json.loads(tau_file.read_text(encoding="utf-8"))
    gate = args.gate or tuned["primary_gate"]
    tau = float(tuned["results"][gate]["choice"]["tau"]) if args.tau is None else float(args.tau)
    probe = QualityProbe.load(paths["probe"])
    learned = None
    if gate == "learned":
        import joblib

        learned = joblib.load(_learned_gate_path(cfg))
    res = evaluate_c4(_gold(args.split), _c1_records(args.model), load_probs(paths["eval_dev"]), tau,
                      probe.thresholds, settings, gate=gate, learned=learned,
                      prompt_version=args.prompt_version, effort=args.effort)
    out = _out_dir(cfg) / f"c4_{args.model}_{args.split}_{gate}.json"
    write_json(out, {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": args.model,
                     "split": args.split, "tuned_on": args.tune_split, **res})
    c4, c1 = res["c4"], res["c1"] or {}
    for k in ("answerable_accuracy", "abstention_f1", "hallucination_rate", "guidance_micro_f1", "assistance"):
        print(f"  {k:<22} C4={c4.get(k)}  C1={c1.get(k)}")
    print(f"  calls avoided: {res['cost']['frac_calls_avoided']:.3f}; savings ${res['cost']['savings_usd']}")
    print(f"wrote {out}")
    return 0


def cmd_fit_gate(args: argparse.Namespace) -> int:
    """Fit the exploratory learned gate on OOF training-pool probabilities + VQA answerable labels."""
    import joblib

    from src import data

    cfg, settings, paths = _settings_and_paths(args.features)
    oof = pd.read_csv(paths["oof"])
    excluded = data.excluded_images()
    if set(oof["image"]) & excluded:
        raise RuntimeError("OOF file contains eval/dev images")
    vqa = pd.concat([data.load_vqa("train"), data.load_vqa("val")], ignore_index=True)
    lab = oof.merge(vqa[["image", "answerable"]], on="image", how="inner")
    labels = [UNREC] + list(settings.guidance_labels)
    gate = LearnedGate.fit(lab, ~lab["answerable"].astype(bool).to_numpy(), labels, seed=settings.seed)
    gate.meta = {"n": int(len(lab)), "unanswerable_rate": float((~lab["answerable"].astype(bool)).mean()),
                 "labels": labels, "coef": gate.model.coef_.ravel().tolist()}
    path = _learned_gate_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gate, path)
    print(f"learned gate on {len(lab)} VQA-labelled training-pool items: coef {dict(zip(labels, np.round(gate.model.coef_.ravel(), 3)))}")
    print(f"wrote {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C4 router (Track F)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pc = sub.add_parser("plan-calls", help="C1 calls needed for tau tuning (dry estimate, no network)")
    pc.add_argument("--split", default="dev")
    pc.add_argument("--models", nargs="+")
    pc.add_argument("--batch", action="store_true", help="price with the Batch API discount")
    for name in ("tune", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--split", default="dev" if name == "tune" else "eval")
        p.add_argument("--gate", choices=list(GATE_METHODS) + (["all"] if name == "tune" else []))
        p.add_argument("--prompt-version")
        p.add_argument("--effort")
        p.add_argument("--features", nargs="+")
        if name == "evaluate":
            p.add_argument("--tune-split", default="dev")
            p.add_argument("--tau", type=float, help="override the tuned tau")
    fg = sub.add_parser("fit-gate", help="fit the exploratory learned gate")
    fg.add_argument("--features", nargs="+")
    args = ap.parse_args(argv)
    from src.runner import setup_logging

    setup_logging("router")
    return {"plan-calls": cmd_plan_calls, "tune": cmd_tune, "evaluate": cmd_evaluate,
            "fit-gate": cmd_fit_gate}[args.cmd](args)


if __name__ == "__main__":
    # Delegate to the importable module so that a LearnedGate pickled by `fit-gate` references
    # `src.router.LearnedGate` rather than `__main__.LearnedGate` (same issue as in src/probe.py).
    from src.router import main as _main  # noqa: PLW0406 (intentional, see comment above)

    raise SystemExit(_main())
