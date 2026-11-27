"""Tests for src/metrics.py. Expected values are computed by hand in the comments."""

import logging
import math

import numpy as np
import pandas as pd
import pytest

from src.backtester import backtest_pair, backtest_sleeves
from src.metrics import (
    IN_SAMPLE_COLUMN,
    OUT_OF_SAMPLE_COLUMN,
    annualized_turnover,
    annualized_volatility,
    beta_alpha,
    cagr,
    calmar_ratio,
    compute_metrics,
    correlation,
    daily_risk_free,
    drawdown_series,
    in_out_sample_table,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    win_rate,
)

SQRT252 = math.sqrt(252)


def rets(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


def returns_from_values(values):
    v = np.asarray(values, dtype=float)
    return rets(v[1:] / v[:-1] - 1)


@pytest.fixture
def r4():
    return rets([0.01, -0.02, 0.03, 0.00])


# ---------------------------------------------------------------- Sharpe / Sortino / vol

def test_sharpe_hand_calculated(r4):
    # mean = 0.005; deviations .005, -.025, .025, -.005; squares sum = 0.0013
    # sample var = 0.0013 / 3 = 0.00043333; std = 0.0208167
    # Sharpe = 0.005 / 0.0208167 * sqrt(252) = 0.240192 * 15.8745 = 3.8129
    assert sharpe_ratio(r4) == pytest.approx(3.812933, rel=1e-6)


def test_annualized_volatility_hand_calculated(r4):
    assert annualized_volatility(r4) == pytest.approx(0.0208167 * SQRT252, rel=1e-5)  # 0.3305


def test_sortino_hand_calculated(r4):
    # downside: min(r, 0) = [0, -0.02, 0, 0]; mean of squares = 0.0004 / 4 = 0.0001; DD = 0.01
    # Sortino = 0.005 / 0.01 * sqrt(252) = 0.5 * 15.8745 = 7.9373
    assert sortino_ratio(r4) == pytest.approx(7.937254, rel=1e-6)


def test_risk_free_conversion_and_use(r4):
    rf_d = daily_risk_free(0.05)
    assert (1 + rf_d) ** 252 == pytest.approx(1.05)        # compounds back to 5%
    # Sharpe with rf equals Sharpe of (r - rf_daily) with rf = 0
    assert sharpe_ratio(r4, rf_annual=0.05) == pytest.approx(sharpe_ratio(r4 - rf_d))
    assert sharpe_ratio(r4, rf_annual=0.05) < sharpe_ratio(r4)


def test_zero_volatility_gives_nan_with_warning(caplog):
    flat = rets([0.001] * 10)
    with caplog.at_level(logging.WARNING):
        assert math.isnan(sharpe_ratio(flat))
        assert math.isnan(sortino_ratio(flat))  # no losing days -> no downside deviation
    assert "zero volatility" in caplog.text


def test_too_few_and_empty_give_nan(caplog):
    with caplog.at_level(logging.WARNING):
        assert math.isnan(sharpe_ratio(rets([0.01])))
        assert math.isnan(annualized_volatility(rets([0.01])))
        assert math.isnan(total_return(rets([])))
        assert math.isnan(max_drawdown(rets([])))
        assert math.isnan(cagr(rets([])))
    assert "at least" in caplog.text


# ---------------------------------------------------------------- total return / CAGR

def test_total_return_and_cagr():
    r = rets([0.10, -0.10])                       # 1.1 * 0.9 = 0.99
    assert total_return(r) == pytest.approx(-0.01)
    g = 1.21 ** (1 / 504) - 1                      # 504 days (2 years) growing 21% in total
    two_years = rets([g] * 504)
    assert total_return(two_years) == pytest.approx(0.21)
    assert cagr(two_years) == pytest.approx(0.10)  # sqrt(1.21) - 1


def test_cagr_nan_when_wiped_out():
    assert math.isnan(cagr(rets([-1.0, 0.1])))


# ---------------------------------------------------------------- drawdown / Calmar

def test_max_drawdown_hand_calculated():
    # value path 100 -> 120 -> 90 -> 108 -> 80 -> 130: worst fall is from the 120 peak to 80
    r = returns_from_values([100, 120, 90, 108, 80, 130])
    assert max_drawdown(r) == pytest.approx(80 / 120 - 1)   # -33.33%
    dd = drawdown_series(r)
    np.testing.assert_allclose(dd, [0.0, 90 / 120 - 1, 108 / 120 - 1, 80 / 120 - 1, 0.0])


def test_drawdown_from_first_day_loss_counts_from_starting_wealth():
    assert max_drawdown(rets([-0.1, 0.05])) == pytest.approx(-0.1)


def test_calmar():
    r = returns_from_values([100, 120, 90, 108, 80, 130])
    assert calmar_ratio(r) == pytest.approx(cagr(r) / (1 / 3))
    assert math.isnan(calmar_ratio(rets([0.01, 0.02])))  # never falls -> no drawdown -> NaN


# ---------------------------------------------------------------- beta / alpha / correlation

def test_beta_alpha_exact():
    bench = rets([0.01, -0.01, 0.02, 0.0, 0.005])
    strat = 2.0 * bench + 0.001                       # exactly beta 2, alpha 0.1% a day
    res = beta_alpha(strat, bench)
    assert res["beta"] == pytest.approx(2.0)
    assert res["alpha_daily"] == pytest.approx(0.001)
    assert res["alpha_annualized"] == pytest.approx(0.252)
    assert correlation(strat, bench) == pytest.approx(1.0)


def test_beta_alpha_uses_excess_returns():
    # With beta = 2 and rf > 0: (r - rf) = a + 2 (b - rf) -> a = r - 2b + rf; so alpha rises by rf_daily
    bench = rets([0.01, -0.01, 0.02, 0.0, 0.005])
    strat = 2.0 * bench
    rf = 0.05
    res = beta_alpha(strat, bench, rf_annual=rf)
    assert res["beta"] == pytest.approx(2.0)
    assert res["alpha_daily"] == pytest.approx(daily_risk_free(rf))


def test_market_neutral_strategy_has_zero_beta():
    bench = rets([0.01, -0.01, 0.01, -0.01])
    strat = rets([0.002, 0.002, -0.002, -0.002])      # unrelated pattern
    assert beta_alpha(strat, bench)["beta"] == pytest.approx(0.0, abs=1e-12)


def test_beta_aligns_on_common_dates_and_handles_too_few(caplog):
    bench = rets([0.01, -0.01, 0.02, 0.0, 0.005])
    strat = 2.0 * bench.iloc[1:]                       # one fewer date
    assert beta_alpha(strat, bench)["beta"] == pytest.approx(2.0)
    with caplog.at_level(logging.WARNING):
        assert math.isnan(beta_alpha(rets([0.01, 0.02]), rets([0.01, 0.02]))["beta"])
        assert math.isnan(beta_alpha(rets([0.01] * 5), rets([0.0] * 5))["beta"])  # flat benchmark


# ---------------------------------------------------------------- trades and turnover

def test_win_rate_counts_completed_trades_only():
    trades = pd.DataFrame({"pnl": [100.0, -50.0, 20.0, 30.0], "status": ["closed", "closed", "closed", "open"]})
    assert win_rate(trades) == pytest.approx(2 / 3)
    assert math.isnan(win_rate(trades.iloc[3:]))       # only an open trade
    assert math.isnan(win_rate(trades.iloc[0:0]))      # none at all


def test_zero_pnl_trade_is_not_a_win():
    trades = pd.DataFrame({"pnl": [0.0, 10.0], "status": ["closed", "closed"]})
    assert win_rate(trades) == 0.5


def test_annualized_turnover_hand_calculated():
    idx = pd.bdate_range("2024-01-01", periods=4)
    opens = pd.DataFrame({"X": [100.0] * 4}, index=idx)
    closes = opens.copy()
    from config.settings import BacktestConfig
    r = backtest_sleeves(opens, closes, pd.DataFrame({"X": [1, 0, 0, 0]}, index=idx), 1_000,
                         config=BacktestConfig(transaction_cost_bps=0.0))
    # buys $1,000 at D2 open, sells $1,000 at D3 open: $2,000 traded; average value $1,000; 4 days
    # turnover = 2000 / 1000 * 252 / 4 = 126
    assert annualized_turnover(r) == pytest.approx(126.0)


# ---------------------------------------------------------------- summary tables

@pytest.fixture
def pair_result():
    idx = pd.bdate_range("2024-03-04", periods=5)
    opens = pd.DataFrame({"A": [100, 110, 111.5, 112.2, 112.5], "B": [60, 60, 60.3, 60.6, 60.0]}, index=idx, dtype=float)
    closes = pd.DataFrame({"A": [100, 111, 112, 113, 112.8], "B": [60, 60.4, 60.5, 60.2, 60.1]}, index=idx, dtype=float)
    return backtest_pair(opens, closes, pd.Series([1, 1, 1, 0, 0], index=idx), 1.5, 100_000)


def test_compute_metrics_contents(pair_result):
    bench = pair_result.returns * 0.5 + 0.0001
    m = compute_metrics(pair_result, bench)
    assert m["Trading days"] == 5
    assert m["Total return"] == pytest.approx(101_046.0551 / 100_000 - 1, abs=1e-8)
    assert m["Total transaction costs ($)"] == pytest.approx(201.25)
    assert m["Completed trades"] == 1 and m["Open trades at end"] == 0
    assert m["Win rate (completed trades)"] == 1.0
    assert m["Beta vs benchmark"] == pytest.approx(2.0)
    assert m["Alpha (annualized, daily x 252)"] == pytest.approx(m["Alpha (daily)"] * 252)


def test_compute_metrics_without_benchmark(pair_result):
    m = compute_metrics(pair_result)
    assert math.isnan(m["Beta vs benchmark"]) and math.isnan(m["Correlation vs benchmark"])


def test_in_out_sample_table_has_separate_labelled_columns(pair_result):
    table = in_out_sample_table(pair_result, pair_result)
    assert list(table.columns) == [IN_SAMPLE_COLUMN, OUT_OF_SAMPLE_COLUMN]
    assert "genuine" in OUT_OF_SAMPLE_COLUMN and "fitting" in IN_SAMPLE_COLUMN
    assert "Sharpe ratio" in table.index


def test_invalid_inputs_raise():
    with pytest.raises(TypeError):
        sharpe_ratio([0.01, 0.02])
    with pytest.raises(ValueError, match="NaN"):
        sharpe_ratio(rets([0.01, float("nan")]))
    with pytest.raises(ValueError):
        daily_risk_free(-1.5)
