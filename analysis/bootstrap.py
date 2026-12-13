"""Vectorised per-item metrics and percentile bootstrap CIs.

Why a second implementation next to ``src.stats.bootstrap_ci``? The results pipeline needs CIs for
~15 metrics x up to 20 systems x several item subsets; calling ``score``-style pandas code 1000
times per CI would take minutes. Here every metric is written as a ratio of *weighted sums over
items*, and one bootstrap resample is a vector of item multiplicities (how often each item was
drawn). With the resamples stacked in a matrix ``C`` (R x n), every metric for every resample is a
few matrix-vector products.

Equivalence with ``src.stats`` (tested in ``tests/test_analysis.py``):
- The resampled indices are ``src.stats._resample_indices(n, R, seed)`` (seed 42, R = 1000), i.e.
  exactly the resamples ``bootstrap_ci`` draws for the same n. Resample r counts item i
  ``C[r, i]`` times, so a sum over the resample equals ``C[r] @ x``.
- CI = ``src.stats._percentile_ci`` (percentile method; NaN resamples dropped; NaN CI if fewer
  than half are valid).
- Point estimates use multiplicities all equal to 1 and are cross-checked against
  ``src.metrics.summarize`` by the pipeline.

Pairing: two systems evaluated on the same (sorted) item list get the same ``C``, so their
resamples are paired automatically (a paired bootstrap of the difference).

Definitions mirror ``src/metrics.py`` (abstention P/R/F1 with positive class = gold-unanswerable;
hallucination = answered on a gold-unanswerable item; guidance micro/macro F1 over the 7 flaw
categories on the "abstained" subset; macro over the categories with a defined F1).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np
import pandas as pd

from src.metrics import UNANSWERABLE_LABEL, vqa_accuracy
from src.prompts import FLAW_CODES
from src.stats import (
    DEFAULT_CONFIDENCE,
    DEFAULT_N_RESAMPLES,
    DEFAULT_SEED,
    _percentile_ci,
    _resample_indices,
)

GUIDANCE_SUBSETS = ("abstained", "unanswerable", "all")

#: Metrics computed for every system (name -> short description used in tables / docs).
METRICS: dict[str, str] = {
    "answerable_accuracy": "official VizWiz accuracy on gold-answerable items (abstention = 0)",
    "correct_rate_answerable": "share of answerable items with vqa_acc >= 0.5 (binary 'correct')",
    "lenient_accuracy_answerable": "SECONDARY lenient accuracy on answerable items (binary)",
    "coverage": "share of answerable items answered",
    "accuracy_when_answering": "official accuracy on answerable items the model answered",
    "abstention_rate": "share of all items abstained on",
    "abstention_precision": "abstention precision (positive = gold-unanswerable)",
    "abstention_recall": "abstention recall",
    "abstention_f1": "abstention F1",
    "hallucination_rate": "answered on gold-unanswerable / gold-unanswerable",
    "guidance_micro_f1": "guidance micro F1 (abstained items with known gold flaws)",
    "guidance_macro_f1": "guidance macro F1 (same items; classes with defined F1)",
    "assistance": "assistance score (default weights)",
    "vizwiz_overall_accuracy": "leaderboard-style accuracy over all items (abstain = 'unanswerable')",
    "parse_failure_rate": "share of responses that failed to parse",
    "refusal_rate": "share of API refusals (stop_reason == refusal)",
    "truncation_rate": "share of responses cut at max_tokens",
}


@dataclass(frozen=True)
class ItemArrays:
    """Per-item outcome arrays of one system on an ordered item list (from ``score_items``)."""

    question_id: np.ndarray
    ans: np.ndarray          # gold answerable
    ab: np.ndarray           # abstained
    acc: np.ndarray          # official VQA accuracy (0 if abstained)
    correct: np.ndarray      # vqa_acc >= 0.5 and answered
    lenient: np.ndarray      # secondary lenient correctness
    halluc: np.ndarray       # answered on a gold-unanswerable item
    parse_fail: np.ndarray
    refusal: np.ndarray
    truncated: np.ndarray
    assist: np.ndarray       # assistance score
    overall: np.ndarray      # VizWiz leaderboard score of the item (NaN if gt unknown)
    gold_known: np.ndarray   # gold flaw set known
    pred: np.ndarray         # (n, 7) predicted flaw categories
    gold: np.ndarray         # (n, 7) gold flaw categories

    @property
    def n(self) -> int:
        return int(self.ans.shape[0])

    def subset(self, mask: np.ndarray) -> ItemArrays:
        m = np.asarray(mask, dtype=bool)
        return ItemArrays(**{f.name: getattr(self, f.name)[m] for f in fields(self)})


def _flaw_matrix(sets: Sequence[object]) -> tuple[np.ndarray, np.ndarray]:
    known = np.array([s is not None for s in sets], dtype=bool)
    mat = np.zeros((len(sets), len(FLAW_CODES)), dtype=bool)
    for i, s in enumerate(sets):
        if s is None:
            continue
        for j, c in enumerate(FLAW_CODES):
            mat[i, j] = c in s
    return mat, known


def item_arrays(scored: pd.DataFrame, gt_answers: Mapping[str, Sequence[str]] | None = None) -> ItemArrays:
    """Arrays from a ``src.metrics.score_items`` frame (row order kept; no excluded rows allowed)."""
    if "excluded" in scored and scored["excluded"].astype(bool).any():
        raise ValueError("item_arrays: excluded rows present; the pipeline uses parse_failure_policy='answer'")
    ab = scored["abstained"].astype(bool).to_numpy()
    if gt_answers is not None:
        overall = np.array([
            vqa_accuracy(UNANSWERABLE_LABEL if a else ans, gt_answers[q])
            for q, a, ans in zip(scored["question_id"], ab, scored["answer"])
        ], dtype=np.float64)
    else:
        overall = np.full(len(scored), np.nan)
    pred, _ = _flaw_matrix([frozenset(p) for p in scored["pred_flaws"]])
    gold, known = _flaw_matrix([None if g is None else frozenset(g) for g in scored["gold_flaws"]])
    return ItemArrays(
        question_id=scored["question_id"].astype(str).to_numpy(),
        ans=scored["answerable"].astype(bool).to_numpy(),
        ab=ab,
        acc=scored["vqa_acc"].astype(float).to_numpy(),
        correct=scored["correct"].astype(bool).to_numpy(),
        lenient=scored["lenient_correct"].astype(bool).to_numpy(),
        halluc=scored["hallucinated"].astype(bool).to_numpy(),
        parse_fail=~scored["parse_ok"].astype(bool).to_numpy(),
        refusal=scored["refusal"].astype(bool).to_numpy(),
        truncated=scored["truncated"].astype(bool).to_numpy(),
        assist=scored["assistance"].astype(float).to_numpy(),
        overall=overall,
        gold_known=known,
        pred=pred,
        gold=gold,
    )


# ---------------------------------------------------------------------------------------------
# Resample multiplicities
# ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _counts_cached(n: int, n_resamples: int, seed: int) -> np.ndarray:
    idx = _resample_indices(n, n_resamples, seed)                 # (R, n), identical to src.stats
    flat = (idx + (np.arange(n_resamples) * n)[:, None]).ravel()
    counts = np.bincount(flat, minlength=n_resamples * n).reshape(n_resamples, n).astype(np.float64)
    counts.setflags(write=False)
    return counts


def counts_matrix(n: int, n_resamples: int = DEFAULT_N_RESAMPLES, seed: int = DEFAULT_SEED) -> np.ndarray:
    """(R, n) matrix: how many times resample r draws item i (read-only, cached)."""
    if n <= 0:
        raise ValueError("counts_matrix: n must be positive")
    return _counts_cached(int(n), int(n_resamples), int(seed))


def _div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _nanmean_rows(x: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(x)
    cnt = valid.sum(axis=1)
    tot = np.where(valid, x, 0.0).sum(axis=1)
    return _div(tot, cnt)


# ---------------------------------------------------------------------------------------------
# Metrics as functions of the multiplicity matrix
# ---------------------------------------------------------------------------------------------
def guidance_counts(C: np.ndarray, a: ItemArrays, subset: str = "abstained") -> dict[str, np.ndarray]:
    """Per-class TP/FP/FN (R, 7) and item count (R,) on a guidance subset (as src.metrics.guidance_scores).

    "abstained": abstained items with known gold; "unanswerable": gold-unanswerable items with known
    gold, an answered item counts as an empty prediction; "all": every item with known gold.
    """
    if subset == "abstained":
        mask = a.ab & a.gold_known
        P = a.pred & mask[:, None]
    elif subset == "unanswerable":
        mask = ~a.ans & a.gold_known
        P = a.pred & (mask & a.ab)[:, None]
    elif subset == "all":
        mask = a.gold_known
        P = a.pred & mask[:, None]
    else:
        raise ValueError(f"subset must be one of {GUIDANCE_SUBSETS}")
    G = a.gold & mask[:, None]
    f = np.float64
    return {
        "tp": C @ (P & G).astype(f),
        "fp": C @ (P & ~G).astype(f),
        "fn": C @ (~P & G).astype(f),
        "n_items": C @ mask.astype(f),
    }


def guidance_stats(g: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    tp, fp, fn = g["tp"], g["fp"], g["fn"]
    TP, FP, FN = tp.sum(axis=1), fp.sum(axis=1), fn.sum(axis=1)
    per_f1 = _div(2 * tp, 2 * tp + fp + fn)
    return {
        "micro_precision": _div(TP, TP + FP),
        "micro_recall": _div(TP, TP + FN),
        "micro_f1": _div(2 * TP, 2 * TP + FP + FN),
        "macro_f1": _nanmean_rows(per_f1),
        "per_precision": _div(tp, tp + fp),
        "per_recall": _div(tp, tp + fn),
        "per_f1": per_f1,
        "support": tp + fn,
        "n_pred": tp + fp,
    }


def compute_metrics(C: np.ndarray, a: ItemArrays) -> dict[str, np.ndarray]:
    """Every metric in ``METRICS`` (plus counts) for each row of ``C`` (shape (R,) each)."""
    f64 = np.float64

    def S(x: np.ndarray) -> np.ndarray:
        return C @ np.asarray(x, dtype=f64)

    ans, ab = a.ans, a.ab
    un = ~ans
    n = S(np.ones(a.n))
    n_ans, n_un = S(ans), S(un)
    tp, fp, fn = S(ab & un), S(ab & ans), S(~ab & un)
    answered_ans = ans & ~ab
    g = guidance_stats(guidance_counts(C, a, "abstained"))
    return {
        "n_items": n,
        "n_answerable": n_ans,
        "n_unanswerable": n_un,
        "answerable_accuracy": _div(S(a.acc * ans), n_ans),
        "correct_rate_answerable": _div(S(a.correct & ans), n_ans),
        "lenient_accuracy_answerable": _div(S(a.lenient & ans), n_ans),
        "coverage": _div(S(answered_ans), n_ans),
        "accuracy_when_answering": _div(S(a.acc * answered_ans), S(answered_ans)),
        "abstention_rate": _div(S(ab), n),
        "abstention_precision": _div(tp, tp + fp),
        "abstention_recall": _div(tp, tp + fn),
        "abstention_f1": _div(2 * tp, 2 * tp + fp + fn),
        "hallucination_rate": _div(S(a.halluc), n_un),
        "guidance_micro_f1": g["micro_f1"],
        "guidance_macro_f1": g["macro_f1"],
        "assistance": _div(S(a.assist), n),
        "vizwiz_overall_accuracy": _div(S(a.overall), n),
        "parse_failure_rate": _div(S(a.parse_fail), n),
        "refusal_rate": _div(S(a.refusal), n),
        "truncation_rate": _div(S(a.truncated), n),
    }


@dataclass(frozen=True)
class CI:
    estimate: float
    low: float
    high: float
    n_valid: int


def ci_from(estimate: float, values: np.ndarray, confidence: float = DEFAULT_CONFIDENCE) -> CI:
    low, high, n_valid = _percentile_ci(np.asarray(values, dtype=np.float64), confidence)
    return CI(float(estimate), low, high, n_valid)


def metrics_with_ci(
    a: ItemArrays,
    names: Sequence[str] | None = None,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, CI]:
    """Point estimate + percentile bootstrap CI for every metric (NaN CI when n == 0)."""
    names = list(names or METRICS)
    if a.n == 0:
        return {k: CI(float("nan"), float("nan"), float("nan"), 0) for k in names}
    est = compute_metrics(np.ones((1, a.n)), a)
    boot = compute_metrics(counts_matrix(a.n, n_resamples, seed), a)
    return {k: ci_from(est[k][0], boot[k], confidence) for k in names}


def guidance_per_class_with_ci(
    a: ItemArrays,
    subset: str,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> pd.DataFrame:
    """Per flaw category: precision/recall/F1 (+ CI for each), support, n_pred, in_macro."""
    if a.n == 0:
        return pd.DataFrame()
    est = guidance_stats(guidance_counts(np.ones((1, a.n)), a, subset))
    boot = guidance_stats(guidance_counts(counts_matrix(a.n, n_resamples, seed), a, subset))
    rows = []
    for j, c in enumerate(FLAW_CODES):
        row = {"flaw": c, "support": int(est["support"][0, j]), "n_pred": int(est["n_pred"][0, j])}
        for m in ("precision", "recall", "f1"):
            ci = ci_from(est[f"per_{m}"][0, j], boot[f"per_{m}"][:, j], confidence)
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = ci.estimate, ci.low, ci.high
        row["in_macro"] = not np.isnan(est["per_f1"][0, j])
        rows.append(row)
    return pd.DataFrame(rows)


def paired_diff(
    a: ItemArrays,
    b: ItemArrays,
    names: Sequence[str],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict[str, tuple[float, float, float, float]]:
    """metric(a) - metric(b) on the same items (paired resamples): (estimate, low, high, p_boot).

    p_boot is the approximate two-sided bootstrap p-value of ``src.stats.paired_bootstrap_diff``.
    """
    if a.n != b.n or not np.array_equal(a.question_id, b.question_id):
        raise ValueError("paired_diff: the two systems must be on the same ordered items")
    if a.n == 0:
        return {k: (float("nan"),) * 4 for k in names}
    one = np.ones((1, a.n))
    C = counts_matrix(a.n, n_resamples, seed)
    ea, eb = compute_metrics(one, a), compute_metrics(one, b)
    ba, bb = compute_metrics(C, a), compute_metrics(C, b)
    out = {}
    for k in names:
        d = ba[k] - bb[k]
        low, high, _ = _percentile_ci(d, confidence)
        valid = d[~np.isnan(d)]
        p = float(min(1.0, 2 * min(np.mean(valid <= 0), np.mean(valid >= 0)))) if valid.size else float("nan")
        out[k] = (float(ea[k][0] - eb[k][0]), low, high, p)
    return out


def paired_rate_diff(
    x_a: np.ndarray,
    x_b: np.ndarray,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float, float]:
    """mean(x_a) - mean(x_b) for paired binary/float outcomes, with a paired percentile CI."""
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    if xa.shape != xb.shape:
        raise ValueError("paired_rate_diff: shape mismatch")
    n = xa.shape[0]
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    C = counts_matrix(n, n_resamples, seed)
    d = (C @ xa - C @ xb) / n
    low, high, _ = _percentile_ci(d, confidence)
    return float(xa.mean() - xb.mean()), low, high


def mean_with_ci(
    x: np.ndarray,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> CI:
    """Mean of a per-item quantity (e.g. thinking tokens, cost) with a percentile bootstrap CI."""
    v = np.asarray(x, dtype=np.float64)
    if v.size == 0:
        return CI(float("nan"), float("nan"), float("nan"), 0)
    C = counts_matrix(v.size, n_resamples, seed)
    return ci_from(float(v.mean()), (C @ v) / v.size, confidence)
