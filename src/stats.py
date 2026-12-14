"""Statistics helpers: bootstrap confidence intervals, paired tests, multiple-comparison correction.

Everything here works on *per-item* data (one row per VizWiz question), because all our
comparisons are between systems evaluated on the same items.

Functions
---------
- ``bootstrap_ci(data, statistic)``: percentile bootstrap 95% CI for any statistic of a set
  of items (mean accuracy, F1, hallucination rate, ...). Items are resampled with
  replacement; the statistic is recomputed on every resample.
- ``paired_bootstrap_diff(data_a, data_b, statistic)``: CI for ``statistic(a) - statistic(b)``
  where a and b are two systems on the *same* items. The *same* resampled item indices are
  used for both systems, which preserves the pairing (item difficulty cancels out).
- ``mcnemar_test(a, b)``: McNemar test for two paired binary outcomes (e.g. "abstained?" or
  "correct?" for system A vs system B on the same items). Exact binomial test when the number
  of discordant pairs is small, chi-square with continuity correction otherwise.
- ``holm(pvalues)``: Holm step-down correction for a family of tests.

Definitional choices (documented for the paper)
-----------------------------------------------
- Bootstrap: 1000 resamples, seed 42 (``configs/paths.yaml``), percentile method
  (2.5th and 97.5th percentiles of the resampled statistic). The point estimate is the
  statistic on the original (non-resampled) data. Percentile intervals are simple and
  transformation-invariant; with n ~ 1500 items they are adequate. BCa would correct for
  bias/skew but is overkill here.
- Statistics that are undefined on some resamples (e.g. precision when nothing is
  predicted positive) return NaN; those resamples are dropped and ``n_valid`` reports how
  many remained. If fewer than half are valid, the CI is NaN.
- Paired bootstrap p-value: two-sided, ``2 * min(P*(d <= 0), P*(d >= 0))`` over resamples,
  capped at 1. This is an approximate, descriptive p-value; the CI is the primary output.
- McNemar: exact (binomial, two-sided) if ``n01 + n10 < 25`` (default, configurable), else
  chi-square with Edwards' continuity correction, via ``statsmodels``.
- Holm: ``statsmodels.stats.multitest.multipletests(method="holm")``; family-wise alpha 0.05.

Speed tip: resampling a wide pandas frame costs ~5 ms per resample at n ~ 4000 (6-13 s per CI).
Pass only the columns the statistic needs (e.g. ``df[["answerable", "hallucinated"]]``) or numpy
arrays (e.g. ``df.loc[df.answerable, "vqa_acc"].to_numpy()`` for a plain mean).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_SEED = 42
DEFAULT_N_RESAMPLES = 1000
DEFAULT_CONFIDENCE = 0.95
MCNEMAR_EXACT_THRESHOLD = 25


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    low: float
    high: float
    n_resamples: int
    n_valid: int
    confidence: float
    method: str = "percentile"

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.estimate, self.low, self.high)


@dataclass(frozen=True)
class PairedBootstrapResult:
    estimate: float  # statistic(a) - statistic(b) on the original data
    low: float
    high: float
    p_value: float  # approximate two-sided bootstrap p-value (see module docstring)
    n_resamples: int
    n_valid: int
    confidence: float
    method: str = "paired percentile"


@dataclass(frozen=True)
class McNemarResult:
    n01: int  # a False, b True
    n10: int  # a True, b False
    statistic: float
    p_value: float
    method: str  # "exact" or "chi2-cc"


def _n_items(data: Any) -> int:
    return len(data)


def _take(data: Any, idx: np.ndarray) -> Any:
    """Select items ``idx`` (with repetition) from arrays, pandas objects or plain sequences."""
    if isinstance(data, np.ndarray):
        return data[idx]
    if hasattr(data, "iloc"):  # pandas Series / DataFrame
        return data.iloc[idx]
    return [data[i] for i in idx]


def resample_indices(n: int, n_resamples: int, seed: int) -> np.ndarray:
    """Bootstrap index matrix of shape (n_resamples, n), drawn with replacement from a seeded RNG.

    Public so that analysis code resamples exactly the same items as the functions in this module.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_resamples, n))


def percentile_ci(values: np.ndarray, confidence: float) -> tuple[float, float, int]:
    """Percentile CI of bootstrap statistics; returns (low, high, n_valid).

    NaN resamples are dropped; the CI is NaN when fewer than half of the resamples are valid.
    """
    valid = values[~np.isnan(values)]
    n_valid = int(valid.size)
    if n_valid < max(1, values.size // 2):
        return float("nan"), float("nan"), n_valid
    alpha = 1.0 - confidence
    low, high = np.percentile(valid, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high), n_valid


def _as_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def bootstrap_ci(
    data: Any,
    statistic: Callable[[Any], float] = np.mean,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> BootstrapResult:
    """Percentile bootstrap CI for ``statistic(data)``.

    ``data`` is a per-item collection (numpy array, pandas object, or list of records).
    ``statistic`` receives a resampled collection of the same kind and returns a float
    (NaN allowed when undefined). Deterministic for a given seed.
    """
    n = _n_items(data)
    if n == 0:
        raise ValueError("bootstrap_ci: empty data")
    if isinstance(data, (list, tuple)) and data and isinstance(data[0], (int, float, bool, np.number)):
        data = np.asarray(data, dtype=float)
    estimate = _as_float(statistic(data))
    idx = resample_indices(n, n_resamples, seed)
    values = np.array([_as_float(statistic(_take(data, row))) for row in idx])
    low, high, n_valid = percentile_ci(values, confidence)
    return BootstrapResult(estimate, low, high, n_resamples, n_valid, confidence)


def paired_bootstrap_diff(
    data_a: Any,
    data_b: Any,
    statistic: Callable[[Any], float] = np.mean,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> PairedBootstrapResult:
    """Paired bootstrap CI for ``statistic(a) - statistic(b)``.

    ``data_a[i]`` and ``data_b[i]`` must refer to the same item (same question_id).
    """
    n = _n_items(data_a)
    if n != _n_items(data_b):
        raise ValueError(f"paired_bootstrap_diff: length mismatch {n} vs {_n_items(data_b)}")
    if n == 0:
        raise ValueError("paired_bootstrap_diff: empty data")
    if isinstance(data_a, (list, tuple)) and data_a and isinstance(data_a[0], (int, float, bool, np.number)):
        data_a = np.asarray(data_a, dtype=float)
        data_b = np.asarray(data_b, dtype=float)
    estimate = _as_float(statistic(data_a)) - _as_float(statistic(data_b))
    idx = resample_indices(n, n_resamples, seed)
    diffs = np.array(
        [_as_float(statistic(_take(data_a, row))) - _as_float(statistic(_take(data_b, row))) for row in idx]
    )
    low, high, n_valid = percentile_ci(diffs, confidence)
    valid = diffs[~np.isnan(diffs)]
    if valid.size == 0:
        p = float("nan")
    else:
        p = float(min(1.0, 2 * min(np.mean(valid <= 0), np.mean(valid >= 0))))
    return PairedBootstrapResult(estimate, low, high, p, n_resamples, n_valid, confidence)


def mcnemar_test(
    a: Sequence[bool] | np.ndarray,
    b: Sequence[bool] | np.ndarray,
    *,
    exact: bool | None = None,
    exact_threshold: int = MCNEMAR_EXACT_THRESHOLD,
) -> McNemarResult:
    """McNemar test for paired binary outcomes ``a[i]``, ``b[i]`` on the same items.

    Only discordant pairs matter: n10 = #(a true, b false), n01 = #(a false, b true).
    H0: P(a true, b false) = P(a false, b true).
    ``exact=None`` -> exact binomial test if n01 + n10 < ``exact_threshold``, else
    chi-square with continuity correction: (|n01 - n10| - 1)^2 / (n01 + n10).
    """
    from statsmodels.stats.contingency_tables import mcnemar

    a_arr = np.asarray(a, dtype=bool)
    b_arr = np.asarray(b, dtype=bool)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"mcnemar_test: shape mismatch {a_arr.shape} vs {b_arr.shape}")
    n11 = int(np.sum(a_arr & b_arr))
    n10 = int(np.sum(a_arr & ~b_arr))
    n01 = int(np.sum(~a_arr & b_arr))
    n00 = int(np.sum(~a_arr & ~b_arr))
    n_disc = n01 + n10
    if n_disc == 0:
        # No discordant pairs: the systems never disagree; no evidence of a difference.
        return McNemarResult(n01, n10, 0.0, 1.0, "exact")
    use_exact = (n_disc < exact_threshold) if exact is None else bool(exact)
    table = [[n11, n10], [n01, n00]]
    res = mcnemar(table, exact=use_exact, correction=True)
    return McNemarResult(
        n01=n01,
        n10=n10,
        statistic=float(res.statistic),
        p_value=float(min(1.0, res.pvalue)),
        method="exact" if use_exact else "chi2-cc",
    )


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down correction. Returns ``(reject, adjusted_pvalues)`` in the input order."""
    from statsmodels.stats.multitest import multipletests

    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)
    reject, p_adj, _, _ = multipletests(p, alpha=alpha, method="holm")
    return reject, p_adj
