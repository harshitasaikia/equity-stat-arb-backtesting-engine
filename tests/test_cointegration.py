"""Tests for src/cointegration.py."""

import logging
import math

import numpy as np
import pandas as pd
import pytest

from config.settings import EXPLORATORY_LABEL
from src.cointegration import (
    STATUS_NOT_SELECTED,
    STATUS_PASSED,
    adf_test,
    analyze_pair,
    compute_spread,
    engle_granger,
    half_life,
    hedge_ratio_ols,
    returns_correlation,
    select_pairs,
)
from src.synthetic import ar1_noise, make_cointegrated_pair, make_independent_random_walks

TRAIN_START, TRAIN_END = "2015-01-01", "2017-12-31"


def series(values, start="2015-01-02"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


@pytest.fixture(scope="module")
def coint_pair():
    return make_cointegrated_pair(seed=42, n_days=1000, alpha=10.0, beta=1.5)


@pytest.fixture(scope="module")
def indep_pair():
    return make_independent_random_walks(seed=7, n_days=1000)


@pytest.fixture(scope="module")
def panel():
    """1000 business days (2015-01-02 .. 2018-11-01); training = 2015-2017 (781 rows).

    C1, C2: cointegrated by construction. I1, I2: independent random walks.
    Training-period EG p-values (fixed seeds): C1 ~1e-14, C2 ~6e-12, I2 ~0.19, I1 ~0.54.
    """
    parts = [
        make_cointegrated_pair(seed=42).rename(columns={"A": "C1A", "B": "C1B"}),
        make_cointegrated_pair(seed=43, alpha=5.0, beta=0.8).rename(columns={"A": "C2A", "B": "C2B"}),
        make_independent_random_walks(seed=7, names=["I1A", "I1B"]),
        make_independent_random_walks(seed=2, names=["I2A", "I2B"]),
    ]
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------- correlation

def test_correlation_of_proportional_prices_is_one():
    a = series(100 + np.random.default_rng(0).normal(0, 1, 50).cumsum())
    assert returns_correlation(a, 2 * a) == pytest.approx(1.0)  # same % moves every day


def test_correlation_of_mirror_returns_is_minus_one():
    # Returns +1%, -1%, +1%, ... for a and the exact opposite for b.
    ra = np.tile([0.01, -0.01], 20)
    a = series(100 * np.cumprod(np.r_[1, 1 + ra]))
    b = series(100 * np.cumprod(np.r_[1, 1 - ra]))
    assert returns_correlation(a, b) == pytest.approx(-1.0)


# ---------------------------------------------------------------- hedge ratio

def test_ols_exact_on_noiseless_data():
    b = series(np.linspace(50, 80, 40))
    a = 3.0 + 2.0 * b
    h = hedge_ratio_ols(a, b)
    assert h.alpha == pytest.approx(3.0)
    assert h.beta == pytest.approx(2.0)
    assert h.r_squared == pytest.approx(1.0)
    np.testing.assert_allclose(h.residuals, 0.0, atol=1e-9)


def test_ols_recovers_known_beta(coint_pair):
    # Tolerance chosen from evidence: over 200 seeds of this generator the
    # median |beta - 1.5| was 0.011 and the 95th percentile 0.036. Seed 42
    # gives 1.531. (OLS's own beta_se, ~0.0045, is too small here because the
    # AR(1) residuals are autocorrelated, so it is not used as the tolerance.)
    h = hedge_ratio_ols(coint_pair["A"], coint_pair["B"])
    assert h.beta == pytest.approx(1.5, abs=0.05)
    assert h.alpha == pytest.approx(10.0, abs=4.0)  # intercept is estimated less precisely
    assert 0.9 < h.r_squared <= 1.0


def test_ols_residuals_are_the_spread(coint_pair):
    a, b = coint_pair["A"], coint_pair["B"]
    h = hedge_ratio_ols(a, b)
    pd.testing.assert_series_equal(h.residuals, compute_spread(a, b, h.alpha, h.beta))
    assert h.residuals.mean() == pytest.approx(0.0, abs=1e-8)  # OLS with intercept -> mean 0


# ---------------------------------------------------------------- Engle-Granger

def test_engle_granger_detects_cointegrated_pair(coint_pair):
    eg = engle_granger(coint_pair["A"], coint_pair["B"])
    assert eg.pvalue < 0.05
    assert eg.statistic < eg.critical_values["5%"]


def test_engle_granger_independent_walks_not_cointegrated(indep_pair):
    eg = engle_granger(indep_pair["A"], indep_pair["B"])
    assert eg.pvalue > 0.05
    assert eg.statistic > eg.critical_values["5%"]


def test_engle_granger_critical_values_structure(coint_pair):
    cv = engle_granger(coint_pair["A"], coint_pair["B"]).critical_values
    assert set(cv) == {"1%", "5%", "10%"}
    assert cv["1%"] < cv["5%"] < cv["10%"] < 0  # stricter level -> more negative


def test_engle_granger_is_asymmetric(indep_pair):
    """A-on-B and B-on-A give different statistics; we always use the configured order."""
    ab = engle_granger(indep_pair["A"], indep_pair["B"])
    ba = engle_granger(indep_pair["B"], indep_pair["A"])
    assert ab.statistic != pytest.approx(ba.statistic)


# ---------------------------------------------------------------- spread

def test_spread_hand_calculated():
    a = series([10.0, 13.0, 13.0])
    b = series([2.0, 3.0, 4.0])
    # S = A - 1 - 2*B: 10-1-4 = 5, 13-1-6 = 6, 13-1-8 = 4
    s = compute_spread(a, b, alpha=1.0, beta=2.0)
    assert s.tolist() == [5.0, 6.0, 4.0]
    assert s.name == "spread"


def test_spread_requires_aligned_series():
    with pytest.raises(ValueError, match="identical dates"):
        compute_spread(series([1.0, 2.0]), series([1.0, 2.0], start="2016-01-01"), 0.0, 1.0)


def test_spread_rejects_non_finite_params():
    with pytest.raises(ValueError, match="finite"):
        compute_spread(series([1.0]), series([1.0]), float("nan"), 1.0)


# ---------------------------------------------------------------- ADF and half-life

def test_adf_stationary_vs_random_walk():
    rng = np.random.default_rng(1)
    stationary = series(ar1_noise(rng, 1000, phi=0.5, noise_std=1.0))
    walk = make_independent_random_walks(seed=7)["A"]
    assert adf_test(stationary).pvalue < 0.05
    assert adf_test(walk).pvalue > 0.05


def test_half_life_exact_geometric_decay():
    # S_t = 100 * 0.5^t  ->  dS_t = -0.5 * S_{t-1} exactly, lambda = -0.5
    s = series(100 * 0.5 ** np.arange(40))
    assert half_life(s) == pytest.approx(math.log(2) / 0.5, rel=1e-6)  # 1.3863


def test_half_life_nan_when_not_mean_reverting(caplog):
    s = series(1.01 ** np.arange(40))  # explosive growth: lambda = +0.01 > 0
    with caplog.at_level(logging.WARNING):
        assert math.isnan(half_life(s))
    assert "no mean reversion" in caplog.text


def test_half_life_close_to_theory_for_ar1():
    # AR(1) with phi = 0.8: lambda = phi - 1 = -0.2  ->  -ln2 / -0.2 = 3.47 days
    rng = np.random.default_rng(5)
    s = series(ar1_noise(rng, 5000, phi=0.8, noise_std=1.0))
    assert half_life(s) == pytest.approx(math.log(2) / 0.2, rel=0.15)


# ---------------------------------------------------------------- analyze_pair: train/test separation

def test_analyze_pair_uses_only_training_data(panel):
    full = analyze_pair(panel, "C1A", "C1B", TRAIN_START, TRAIN_END)
    train_only = analyze_pair(panel.loc[:TRAIN_END], "C1A", "C1B", TRAIN_START, TRAIN_END)
    assert full.n_obs == train_only.n_obs == 781
    assert full.hedge.beta == train_only.hedge.beta
    assert full.hedge.alpha == train_only.hedge.alpha
    assert full.engle_granger.pvalue == train_only.engle_granger.pvalue
    assert full.half_life == train_only.half_life
    assert full.train_end <= pd.Timestamp(TRAIN_END)


def test_changing_test_period_prices_does_not_change_estimates(panel):
    altered = panel.copy()
    altered.loc["2018-01-01":, "C1A"] *= 3.0  # wreck the test period
    a = analyze_pair(panel, "C1A", "C1B", TRAIN_START, TRAIN_END)
    b = analyze_pair(altered, "C1A", "C1B", TRAIN_START, TRAIN_END)
    assert a.hedge.beta == b.hedge.beta
    assert a.engle_granger.statistic == b.engle_granger.statistic


# ---------------------------------------------------------------- select_pairs

CANDIDATES = [("I1A", "I1B"), ("C1A", "C1B"), ("I2A", "I2B")]


def test_selection_adds_exploratory_pair_when_too_few_pass(panel):
    table, analyses = select_pairs(panel, CANDIDATES, TRAIN_START, TRAIN_END, min_pairs=2)
    # Ranked by p-value: C1 (~1e-14), I2 (~0.19), I1 (~0.54)
    assert table["pair"].tolist() == ["C1A/C1B", "I2A/I2B", "I1A/I1B"]
    assert table["rank"].tolist() == [1, 2, 3]
    assert table["status"].tolist() == [STATUS_PASSED, EXPLORATORY_LABEL, STATUS_NOT_SELECTED]
    assert table["selected"].tolist() == [True, True, False]
    assert EXPLORATORY_LABEL == "failed cointegration threshold: exploratory"
    assert set(analyses) == {"I1A/I1B", "C1A/C1B", "I2A/I2B"}


def test_selection_no_exploratory_when_enough_pass(panel):
    candidates = CANDIDATES + [("C2A", "C2B")]
    table, _ = select_pairs(panel, candidates, TRAIN_START, TRAIN_END, min_pairs=2)
    selected = table[table["selected"]]
    assert set(selected["pair"]) == {"C1A/C1B", "C2A/C2B"}
    assert (selected["status"] == STATUS_PASSED).all()
    assert EXPLORATORY_LABEL not in table["status"].tolist()


def test_selection_all_passing_pairs_traded_even_above_min(panel):
    table, _ = select_pairs(panel, [("C1A", "C1B"), ("C2A", "C2B")], TRAIN_START, TRAIN_END, min_pairs=1)
    assert table["selected"].all()


def test_selection_none_pass_gives_two_exploratory(panel):
    table, _ = select_pairs(panel, [("I1A", "I1B"), ("I2A", "I2B")], TRAIN_START, TRAIN_END)
    assert (table["status"] == EXPLORATORY_LABEL).all()


def test_selection_identical_with_or_without_test_data(panel):
    t_full, _ = select_pairs(panel, CANDIDATES, TRAIN_START, TRAIN_END)
    t_train, _ = select_pairs(panel.loc[:TRAIN_END], CANDIDATES, TRAIN_START, TRAIN_END)
    pd.testing.assert_frame_equal(t_full, t_train)


def test_selection_table_values_match_analysis(panel):
    table, analyses = select_pairs(panel, CANDIDATES, TRAIN_START, TRAIN_END)
    row = table.set_index("pair").loc["C1A/C1B"]
    an = analyses["C1A/C1B"]
    assert row["beta"] == an.hedge.beta
    assert row["eg_pvalue"] == an.engle_granger.pvalue
    assert row["beta"] == pytest.approx(1.5, abs=0.03)


# ---------------------------------------------------------------- invalid inputs

def test_missing_ticker_raises(panel):
    with pytest.raises(ValueError, match="not found"):
        analyze_pair(panel, "C1A", "XYZ", TRAIN_START, TRAIN_END)


def test_same_ticker_raises(panel):
    with pytest.raises(ValueError, match="different"):
        analyze_pair(panel, "C1A", "C1A", TRAIN_START, TRAIN_END)


def test_nan_prices_raise(panel):
    bad = panel.copy()
    bad.iloc[10, bad.columns.get_loc("C1A")] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        analyze_pair(bad, "C1A", "C1B", TRAIN_START, TRAIN_END)


def test_too_few_observations_raise(panel):
    with pytest.raises(ValueError, match="at least"):
        analyze_pair(panel, "C1A", "C1B", "2015-01-01", "2015-01-20")


def test_train_start_after_end_raises(panel):
    with pytest.raises(ValueError, match="before"):
        analyze_pair(panel, "C1A", "C1B", "2017-12-31", "2015-01-01")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"candidate_pairs": []}, "empty"),
        ({"significance": 0.0}, "significance"),
        ({"significance": 1.5}, "significance"),
        ({"min_pairs": 0}, "min_pairs"),
        ({"candidate_pairs": [("C1A", "C1B"), ("C1A", "C1B")]}, "Duplicate"),
    ],
)
def test_select_pairs_invalid_args(panel, kwargs, match):
    args = {"candidate_pairs": CANDIDATES, "significance": 0.05, "min_pairs": 2} | kwargs
    with pytest.raises(ValueError, match=match):
        select_pairs(panel, train_start=TRAIN_START, train_end=TRAIN_END, **args)
