"""Tests for src/stats.py (bootstrap CIs, paired bootstrap, McNemar, Holm)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.stats import bootstrap_ci, holm, mcnemar_test, paired_bootstrap_diff


# ---------------------------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------------------------
def test_bootstrap_constant_data_has_zero_width():
    r = bootstrap_ci(np.full(50, 0.7))
    assert r.as_tuple() == pytest.approx((0.7, 0.7, 0.7))
    assert r.n_resamples == 1000 and r.n_valid == 1000


def test_bootstrap_is_deterministic_for_a_seed():
    x = np.random.default_rng(0).random(200)
    assert bootstrap_ci(x).as_tuple() == bootstrap_ci(x).as_tuple()
    assert bootstrap_ci(x, seed=1).as_tuple() != bootstrap_ci(x, seed=2).as_tuple()


def test_bootstrap_mean_matches_normal_approximation():
    # 1000 Bernoulli outcomes with mean exactly 0.3. Normal-theory 95% CI half-width:
    # 1.96 * sqrt(0.3 * 0.7 / 1000) = 1.96 * 0.01449 = 0.0284. Percentile bootstrap should agree
    # to within Monte-Carlo error (~0.005 with 1000 resamples).
    x = np.array([1] * 300 + [0] * 700, dtype=float)
    r = bootstrap_ci(x)
    assert r.estimate == pytest.approx(0.3)
    assert r.low == pytest.approx(0.3 - 0.0284, abs=0.006)
    assert r.high == pytest.approx(0.3 + 0.0284, abs=0.006)


def test_bootstrap_on_records_and_dataframes():
    df = pd.DataFrame({"y": [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]})
    r_df = bootstrap_ci(df, lambda d: d["y"].mean())
    r_list = bootstrap_ci([{"y": v} for v in df["y"]], lambda recs: np.mean([r["y"] for r in recs]))
    assert r_df.estimate == pytest.approx(0.7)
    # same seed + same indices -> identical CIs whatever the container
    assert r_df.as_tuple() == pytest.approx(r_list.as_tuple())
    r_num = bootstrap_ci([1, 0, 1, 1, 0, 1, 0, 1, 1, 1])  # plain list of numbers
    assert r_num.as_tuple() == pytest.approx(r_df.as_tuple())


def test_bootstrap_drops_undefined_resamples():
    # statistic undefined (NaN) whenever the resample has no positive -> those resamples are dropped
    x = np.array([1.0] + [0.0] * 9)

    def stat(v):
        return float("nan") if v.sum() == 0 else float(v.mean())

    r = bootstrap_ci(x, stat)
    # P(no positive in a resample of 10) = 0.9^10 = 0.349 -> about 650 valid resamples
    assert 550 < r.n_valid < 750
    assert not math.isnan(r.low)


def test_bootstrap_empty_raises():
    with pytest.raises(ValueError):
        bootstrap_ci(np.array([]))


def test_paired_bootstrap_identical_systems():
    x = np.random.default_rng(1).random(100)
    r = paired_bootstrap_diff(x, x.copy())
    assert (r.estimate, r.low, r.high) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_detects_shift_and_keeps_pairing():
    rng = np.random.default_rng(2)
    base = rng.random(300)
    a, b = base + 0.1, base  # every item improves by exactly 0.1
    r = paired_bootstrap_diff(a, b)
    # pairing cancels item difficulty: every resampled difference is exactly 0.1
    assert (r.estimate, r.low, r.high) == pytest.approx((0.1, 0.1, 0.1))
    assert r.p_value == 0.0
    with pytest.raises(ValueError):
        paired_bootstrap_diff(a, b[:-1])


def test_paired_bootstrap_no_difference_has_large_p():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 500).astype(float)
    b = rng.permutation(a)  # same mean, unrelated pairing
    r = paired_bootstrap_diff(a, b)
    assert r.estimate == pytest.approx(0.0)
    assert r.low < 0 < r.high
    assert r.p_value > 0.5


# ---------------------------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------------------------
def pairs(n11, n10, n01, n00):
    a = [True] * n11 + [True] * n10 + [False] * n01 + [False] * n00
    b = [True] * n11 + [False] * n10 + [True] * n01 + [False] * n00
    return a, b


def test_mcnemar_exact_hand_computed():
    # n10 = 6, n01 = 0 -> exact two-sided binomial: 2 * P(X <= 0 | n=6, p=0.5) = 2 * (1/64) = 0.03125
    r = mcnemar_test(*pairs(n11=20, n10=6, n01=0, n00=10))
    assert (r.n10, r.n01, r.method) == (6, 0, "exact")
    assert r.p_value == pytest.approx(0.03125)
    # n10 = 5, n01 = 1 -> 2 * P(X <= 1 | n=6) = 2 * (1 + 6)/64 = 14/64 = 0.21875
    r = mcnemar_test(*pairs(n11=3, n10=5, n01=1, n00=3))
    assert r.p_value == pytest.approx(0.21875)


def test_mcnemar_chi2_with_continuity_correction():
    # n01 = 10, n10 = 25 (35 discordant >= 25 -> chi-square):
    # stat = (|10 - 25| - 1)^2 / (10 + 25) = 14^2 / 35 = 196 / 35 = 5.6 ; p = P(chi2_1 > 5.6)
    from scipy.stats import chi2

    r = mcnemar_test(*pairs(n11=100, n10=25, n01=10, n00=50))
    assert r.method == "chi2-cc"
    assert r.statistic == pytest.approx(5.6)
    assert r.p_value == pytest.approx(chi2.sf(5.6, df=1))
    # forcing exact on the same data gives the binomial p-value: 2 * P(X <= 10 | n=35)
    from scipy.stats import binom

    r_exact = mcnemar_test(*pairs(n11=100, n10=25, n01=10, n00=50), exact=True)
    assert r_exact.p_value == pytest.approx(min(1.0, 2 * binom.cdf(10, 35, 0.5)))


def test_mcnemar_no_discordant_pairs():
    r = mcnemar_test(*pairs(n11=5, n10=0, n01=0, n00=5))
    assert r.p_value == 1.0 and r.n01 == r.n10 == 0


def test_mcnemar_shape_mismatch():
    with pytest.raises(ValueError):
        mcnemar_test([True, False], [True])


# ---------------------------------------------------------------------------------------------
# Holm
# ---------------------------------------------------------------------------------------------
def test_holm_hand_computed():
    # p = [0.01, 0.04, 0.03, 0.005], m = 4. Sorted: 0.005, 0.01, 0.03, 0.04.
    # Multiply by (m - rank + 1): 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04.
    # Enforce monotonicity (running max): 0.02, 0.03, 0.06, 0.06.
    # Back to input order: [0.03, 0.06, 0.06, 0.02]; reject at alpha 0.05: [T, F, F, T].
    reject, p_adj = holm([0.01, 0.04, 0.03, 0.005])
    assert p_adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert list(reject) == [True, False, False, True]


def test_holm_empty():
    reject, p_adj = holm([])
    assert reject.size == 0 and p_adj.size == 0
