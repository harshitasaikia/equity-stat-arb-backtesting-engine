"""Tests for src/indicators.py.

Expected values are hand-calculated (see comments), not produced by the code
under test.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.indicators import (
    log_returns,
    normalize_to_base,
    rolling_mean,
    rolling_std,
    rolling_zscore,
    simple_returns,
    trailing_return,
)
from src.synthetic import make_tiny_price_series


def series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


@pytest.fixture
def tiny():
    # 100, 102, 96.9, 96.9, 101.745, 99.7101
    return make_tiny_price_series()


# ---------------------------------------------------------------- returns

def test_simple_returns_hand_calculated(tiny):
    r = simple_returns(tiny)
    assert math.isnan(r.iloc[0])  # no previous day
    # 102/100-1, 96.9/102-1, 96.9/96.9-1, 101.745/96.9-1, 99.7101/101.745-1
    np.testing.assert_allclose(r.iloc[1:], [0.02, -0.05, 0.0, 0.05, -0.02], atol=1e-12)


def test_log_returns_hand_calculated(tiny):
    r = log_returns(tiny)
    assert math.isnan(r.iloc[0])
    # ln(1.02), ln(0.95), ln(1), ln(1.05), ln(0.98)
    expected = [0.0198026273, -0.0512932944, 0.0, 0.0487901642, -0.0202027073]
    np.testing.assert_allclose(r.iloc[1:], expected, atol=1e-9)


def test_log_return_equals_log_of_one_plus_simple(tiny):
    np.testing.assert_allclose(log_returns(tiny).iloc[1:], np.log1p(simple_returns(tiny).iloc[1:]))


def test_returns_keep_index_and_name(tiny):
    r = simple_returns(tiny)
    assert r.index.equals(tiny.index)
    assert r.name == "TINY"


def test_returns_on_dataframe_are_column_wise(tiny):
    df = pd.DataFrame({"X": tiny, "Y": tiny * 3})  # scaling prices does not change returns
    r = simple_returns(df)
    assert list(r.columns) == ["X", "Y"]
    pd.testing.assert_series_equal(r["X"], r["Y"], check_names=False)
    pd.testing.assert_series_equal(r["X"], simple_returns(tiny), check_names=False)


def test_trailing_return_hand_calculated(tiny):
    r = trailing_return(tiny, lookback=2)
    assert r.iloc[:2].isna().all()
    # 96.9/100-1, 96.9/102-1, 101.745/96.9-1, 99.7101/96.9-1
    np.testing.assert_allclose(r.iloc[2:], [-0.031, -0.05, 0.05, 0.029], atol=1e-12)


def test_trailing_return_lookback_1_equals_simple_returns(tiny):
    pd.testing.assert_series_equal(trailing_return(tiny, 1), simple_returns(tiny))


def test_normalize_to_base(tiny):
    n = normalize_to_base(tiny)
    assert n.iloc[0] == 100.0
    assert n.iloc[1] == pytest.approx(102.0)   # 100 * 102 / 100
    assert n.iloc[2] == pytest.approx(96.9)
    df = normalize_to_base(pd.DataFrame({"X": tiny, "Y": tiny * 5}), base=1.0)
    pd.testing.assert_series_equal(df["X"], df["Y"], check_names=False)


# ---------------------------------------------------------------- rolling statistics

def test_rolling_mean_hand_calculated():
    m = rolling_mean(series([1, 2, 3, 4, 5]), window=3)
    assert m.iloc[:2].isna().all()  # warm-up: window - 1 NaNs
    np.testing.assert_allclose(m.iloc[2:], [2.0, 3.0, 4.0])  # (1+2+3)/3, (2+3+4)/3, (3+4+5)/3


def test_rolling_std_hand_calculated():
    # Windows of 4 (sample std, divide by n-1):
    #   (2,4,4,4): mean 3.5, squared deviations 2.25+0.25*3 = 3.0, /3 = 1.0     -> std 1.0
    #   (4,4,4,5): mean 4.25, squared deviations 0.0625*3+0.5625 = 0.75, /3 = 0.25 -> std 0.5
    s = rolling_std(series([2, 4, 4, 4, 5]), window=4)
    assert s.iloc[:3].isna().all()
    np.testing.assert_allclose(s.iloc[3:], [1.0, 0.5], atol=1e-12)


def test_rolling_zscore_hand_calculated():
    z = rolling_zscore(series([1, 2, 3, 4, 10]), window=3)
    assert z.iloc[:2].isna().all()
    # (1,2,3): (3-2)/1 = 1.  (2,3,4): (4-3)/1 = 1.
    # (3,4,10): mean 17/3 = 5.6667, sample std sqrt(28.6667/2) = 3.78594 -> (10-5.6667)/3.78594
    np.testing.assert_allclose(z.iloc[2:], [1.0, 1.0, 1.1445861782], atol=1e-9)


def test_zero_rolling_std_gives_nan_not_inf():
    z = rolling_zscore(series([5, 5, 5, 5, 5]), window=3)
    assert z.isna().all()
    assert not np.isinf(z).any()


def test_zscore_recovers_after_constant_stretch():
    z = rolling_zscore(series([5, 5, 5, 6]), window=3)
    assert math.isnan(z.iloc[2])  # window (5,5,5): std 0 -> NaN
    # window (5,5,6): mean 5.3333, std 0.57735 -> (6-5.3333)/0.57735 = 1.1547
    assert z.iloc[3] == pytest.approx(1.1547005384)


def test_zscore_works_with_negative_values():
    """A spread can be negative; z-scores must still work."""
    z = rolling_zscore(series([-1, -2, -3]), window=3)
    assert z.iloc[2] == pytest.approx(-1.0)  # mean -2, std 1 -> (-3 - -2)/1


def test_window_longer_than_data_gives_all_nan():
    assert rolling_zscore(series([1, 2, 3]), window=10).isna().all()


def test_rolling_on_dataframe_matches_each_column():
    df = pd.DataFrame({"a": series([1, 2, 3, 4, 10]), "b": series([2, 4, 4, 4, 5])})
    z = rolling_zscore(df, window=3)
    pd.testing.assert_series_equal(z["a"], rolling_zscore(df["a"], 3))
    pd.testing.assert_series_equal(z["b"], rolling_zscore(df["b"], 3))


# ---------------------------------------------------------------- no look-ahead

@pytest.mark.parametrize(
    "func",
    [
        lambda s: simple_returns(s),
        lambda s: log_returns(s),
        lambda s: trailing_return(s, 5),
        lambda s: rolling_mean(s, 5),
        lambda s: rolling_std(s, 5),
        lambda s: rolling_zscore(s, 5),
    ],
)
def test_changing_future_values_does_not_change_past_outputs(func):
    rng = np.random.default_rng(0)
    original = series(100 + rng.normal(0, 1, 40).cumsum())
    changed = original.copy()
    t = 25
    changed.iloc[t + 1:] *= 1.5  # alter everything AFTER day t

    before = func(original).iloc[: t + 1]
    after = func(changed).iloc[: t + 1]
    pd.testing.assert_series_equal(before, after)


# ---------------------------------------------------------------- invalid inputs

@pytest.mark.parametrize("func", [rolling_std, rolling_zscore])
@pytest.mark.parametrize("window", [1, 0, -3])
def test_window_below_two_raises(func, window):
    with pytest.raises(ValueError, match="window"):
        func(series([1, 2, 3]), window)


def test_rolling_mean_window_zero_raises():
    with pytest.raises(ValueError):
        rolling_mean(series([1, 2, 3]), 0)


@pytest.mark.parametrize("window", [2.5, "3", True])
def test_non_integer_window_raises(window):
    with pytest.raises(TypeError):
        rolling_zscore(series([1, 2, 3]), window)


def test_lookback_zero_raises(tiny):
    with pytest.raises(ValueError, match="lookback"):
        trailing_return(tiny, 0)


@pytest.mark.parametrize("func", [simple_returns, log_returns])
def test_returns_reject_bad_prices(func):
    with pytest.raises(ValueError, match="NaN"):
        func(series([100, np.nan, 101]))
    with pytest.raises(ValueError, match="positive"):
        func(series([100, 0, 101]))
    with pytest.raises(ValueError, match="positive"):
        func(series([100, -5, 101]))


def test_empty_input_raises():
    with pytest.raises(ValueError, match="empty"):
        simple_returns(pd.Series(dtype=float))
    with pytest.raises(ValueError, match="empty"):
        rolling_mean(pd.Series(dtype=float), 3)


def test_non_pandas_input_raises():
    with pytest.raises(TypeError):
        rolling_mean([1, 2, 3], 2)
