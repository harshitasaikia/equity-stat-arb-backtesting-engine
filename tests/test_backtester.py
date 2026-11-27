"""Tests for src/backtester.py.

The worked example below is computed BY HAND in the comments and checked
against the engine to the cent.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from config.settings import BacktestConfig, PairsConfig
from src.backtester import (
    PairInput,
    backtest_pair,
    backtest_pairs_portfolio,
    backtest_sleeves,
    combine_results,
)
from src.strategies import run_pairs_strategy
from src.synthetic import make_cointegrated_pair, make_open_prices

DAILY_BORROW = 0.005 / 252
NO_COSTS = BacktestConfig(transaction_cost_bps=0.0, borrow_fee_annual=0.0)


# ---------------------------------------------------------------- the worked example

@pytest.fixture
def example():
    """5 days, beta = 1.5, $100,000.

    Signal: long spread decided at the close of D1, exit decided at the close of D4.
    -> entry executes at the OPEN of D2, exit at the OPEN of D5.
    """
    idx = pd.bdate_range("2024-03-04", periods=5)  # Mon D1 .. Fri D5
    opens = pd.DataFrame({"A": [100, 110, 111.5, 112.2, 112.5], "B": [60, 60, 60.3, 60.6, 60.0]}, index=idx, dtype=float)
    closes = pd.DataFrame({"A": [100, 111, 112, 113, 112.8], "B": [60, 60.4, 60.5, 60.2, 60.1]}, index=idx, dtype=float)
    position = pd.Series([1, 1, 1, 0, 0], index=idx)
    return opens, closes, position


def test_worked_example_by_hand(example):
    opens, closes, position = example
    r = backtest_pair(opens, closes, position, beta=1.5, initial_capital=100_000)

    # Sizing at D2 open: n*110 + 1.5*n*60 = 100,000  ->  n*200 = 100,000  ->  n = 500
    assert r.positions["A"].tolist() == [0, 500, 500, 500, 0]
    assert r.positions["B"].tolist() == [0, -750, -750, -750, 0]

    # Entry costs: 0.001*500*110 = 55 (A leg) + 0.001*750*60 = 45 (B leg) = 100
    # Exit costs:  0.001*500*112.5 = 56.25 + 0.001*750*60 = 45 = 101.25
    assert r.daily["transaction_costs"].tolist() == pytest.approx([0, 100, 0, 0, 101.25])

    # Borrow on the short B leg at each close while held: (0.005/252) * 750 * close_B
    expected_borrow = [0, 750 * 60.4 * DAILY_BORROW, 750 * 60.5 * DAILY_BORROW, 750 * 60.2 * DAILY_BORROW, 0]
    np.testing.assert_allclose(r.daily["borrow_costs"], expected_borrow)  # 0.89881, 0.90030, 0.89583

    # Cash: 100,000 - 55,000 (buy A) + 45,000 (short B) - 100 (costs) - 0.89881 (borrow) = 89,899.10119
    # Value D2 = cash + 500*111 - 750*60.4 = 89,899.10119 + 55,500 - 45,300 = 100,099.10119
    b = expected_borrow
    v2 = 100_000 - 55_000 + 45_000 - 100 - b[1] + 500 * 111 - 750 * 60.4
    v3 = 100_000 - 55_000 + 45_000 - 100 - b[1] - b[2] + 500 * 112 - 750 * 60.5
    v4 = 100_000 - 55_000 + 45_000 - 100 - b[1] - b[2] - b[3] + 500 * 113 - 750 * 60.2
    # D5: sell 500 A at 112.5 (+56,250), buy back 750 B at 60 (-45,000), costs 101.25; no shares left
    v5 = 100_000 - 55_000 + 45_000 - 100 - sum(b) + 56_250 - 45_000 - 101.25
    np.testing.assert_allclose(r.value, [100_000, v2, v3, v4, v5], rtol=0, atol=1e-6)
    assert v5 == pytest.approx(101_046.0551, abs=1e-4)

    # Gross P&L on D2 is the open->close move only: 500*(111-110) - 750*(60.4-60) = 500 - 300 = 200
    assert r.daily["gross_pnl"].iloc[1] == pytest.approx(200.0)

    # Trade P&L = price P&L - costs - borrow = 500*(112.5-110) + (-750)*(60-60) - 201.25 - sum(borrow)
    t = r.trades.iloc[0]
    assert t["pnl"] == pytest.approx(1_250 - 201.25 - sum(b))
    assert t["transaction_costs"] == pytest.approx(201.25)
    assert t["borrow_costs"] == pytest.approx(sum(b))
    assert t["entry_date"] == opens.index[1] and t["exit_date"] == opens.index[4]
    assert t["entry_signal_date"] == opens.index[0] and t["exit_signal_date"] == opens.index[3]
    assert t["status"] == "closed" and t["direction"] == 1


def test_overnight_gap_before_execution_is_not_captured(example):
    """Look-ahead test 2: A jumps from 100 (D1 close) to 110 (D2 open). That +10 is not earned."""
    opens, closes, position = example
    r = backtest_pair(opens, closes, position, beta=1.5, initial_capital=100_000, config=NO_COSTS)
    assert r.daily["net_pnl"].iloc[0] == 0.0
    assert r.daily["net_pnl"].iloc[1] == pytest.approx(500 * (111 - 110) - 750 * (60.4 - 60))


def test_costs_reduce_value_by_exactly_their_amount(example):
    opens, closes, position = example
    with_costs = backtest_pair(opens, closes, position, 1.5, 100_000)
    free = backtest_pair(opens, closes, position, 1.5, 100_000, config=NO_COSTS)
    expected_costs = 100 + 101.25 + 750 * DAILY_BORROW * (60.4 + 60.5 + 60.2)
    assert free.value.iloc[-1] - with_costs.value.iloc[-1] == pytest.approx(expected_costs, abs=1e-9)
    # cost-free gross and net P&L are identical
    pd.testing.assert_series_equal(free.daily["gross_pnl"], free.daily["net_pnl"], check_names=False)


def test_transaction_cost_charged_on_each_leg(example):
    opens, closes, position = example
    cfg = BacktestConfig(transaction_cost_bps=10.0, borrow_fee_annual=0.0)
    r = backtest_pair(opens, closes, position, 1.5, 100_000, config=cfg)
    entry_cost = r.daily["transaction_costs"].iloc[1]
    a_leg, b_leg = 0.001 * 500 * 110, 0.001 * 750 * 60
    assert entry_cost == pytest.approx(a_leg + b_leg)
    assert entry_cost != pytest.approx(a_leg)  # not just one leg


# ---------------------------------------------------------------- sizing

@pytest.mark.parametrize("state", [1, -1])
def test_pair_sizing_gross_exposure_signs_and_ratio(example, state):
    opens, closes, _ = example
    position = pd.Series([state, state, 0, 0, 0], index=opens.index)
    beta, capital, gross = 1.37, 80_000, 1.0
    r = backtest_pair(opens, closes, position, beta, capital, gross_exposure=gross)
    sa, sb = r.positions.iloc[1]
    # gross exposure measured at the EXECUTION (open) prices equals the target
    assert abs(sa) * opens["A"].iloc[1] + abs(sb) * opens["B"].iloc[1] == pytest.approx(gross * capital)
    assert np.sign(sa) == state and np.sign(sb) == -state
    assert sb / sa == pytest.approx(-beta)


def test_gross_exposure_multiplier(example):
    opens, closes, position = example
    r = backtest_pair(opens, closes, position, 1.5, 100_000, gross_exposure=2.0)
    assert r.positions["A"].iloc[1] == pytest.approx(1000)


def test_share_counts_fixed_while_holding(example):
    opens, closes, position = example
    r = backtest_pair(opens, closes, position, 1.5, 100_000)
    held = r.positions.iloc[1:4]
    assert (held.nunique() == 1).all()  # same shares on D2, D3, D4 although prices moved


def test_sizing_uses_previous_close_equity_for_second_trade():
    idx = pd.bdate_range("2024-01-01", periods=6)
    opens = pd.DataFrame({"A": [100, 100, 100, 110, 100, 100], "B": [50.0] * 6}, index=idx, dtype=float)
    closes = pd.DataFrame({"A": [100, 100, 110, 100, 100, 100], "B": [50.0] * 6}, index=idx, dtype=float)
    position = pd.Series([1, 1, 0, 1, 0, 0], index=idx)
    r = backtest_pair(opens, closes, position, 1.0, 10_000, config=NO_COSTS)
    # Trade 1: signal D1 close -> enter D2 open: n = 10,000 / (100 + 50) = 66.667
    #          exit signal D3 close -> exit D4 open at A = 110: profit 66.667 * 10 = 666.67
    # D4: flat.  Trade 2: signal D4 close -> enter D5 open, sized on equity at D4 close
    #          = 10,666.67  ->  n = 10,666.67 / 150 = 71.111
    assert r.positions["A"].tolist() == pytest.approx(
        [0, 10_000 / 150, 10_000 / 150, 0, (10_000 + 10_000 / 15) / 150, 0]
    )


# ---------------------------------------------------------------- borrow

def test_borrow_only_on_short_leg(example):
    opens, closes, position = example
    r1 = backtest_pair(opens, closes, position, 1.5, 100_000)
    closes_a_changed = closes.copy()
    closes_a_changed["A"] *= 2.0   # the long leg's price must not affect borrow
    r2 = backtest_pair(opens, closes_a_changed, position, 1.5, 100_000)
    pd.testing.assert_series_equal(r1.daily["borrow_costs"], r2.daily["borrow_costs"])


def test_short_spread_borrows_on_a_leg(example):
    opens, closes, _ = example
    position = pd.Series([-1, -1, 0, 0, 0], index=opens.index)
    r = backtest_pair(opens, closes, position, 1.5, 100_000)
    short_a = -r.positions["A"].iloc[1]
    assert short_a == pytest.approx(500)
    assert r.daily["borrow_costs"].iloc[1] == pytest.approx(DAILY_BORROW * 500 * closes["A"].iloc[1])


def test_long_only_sleeves_pay_no_borrow(example):
    opens, closes, _ = example
    signals = pd.DataFrame(1, index=opens.index, columns=opens.columns)
    r = backtest_sleeves(opens, closes, signals, 100_000)
    assert (r.daily["borrow_costs"] == 0).all()


# ---------------------------------------------------------------- look-ahead / timing

def test_no_pnl_before_first_execution_on_strategy_output():
    """Look-ahead test 2 on a real strategy run: value is flat until the first trade executes."""
    pair = make_cointegrated_pair(seed=42, n_days=400)
    opens = make_open_prices(pair, seed=1)
    strat = run_pairs_strategy(pair["A"], pair["B"], 10.0, 1.5, PairsConfig(zscore_window=20))
    r = backtest_pair(opens, pair, strat.position, 1.5, 100_000, events=strat.events)

    first_signal = strat.events["date"].iloc[0]
    first_exec_i = pair.index.get_loc(first_signal) + 1
    assert (r.value.iloc[:first_exec_i] == 100_000).all()
    assert (r.daily["net_pnl"].iloc[:first_exec_i] == 0).all()
    assert r.trades["entry_date"].iloc[0] == pair.index[first_exec_i]
    # trade log picks up z and reasons from the state machine
    assert r.trades["entry_z"].notna().all()
    assert set(r.trades["reason"]) <= {"exit_mean_reversion", "exit_stop", "open_at_end"}


def test_signal_on_last_day_never_executes(example):
    opens, closes, _ = example
    position = pd.Series([0, 0, 0, 0, 1], index=opens.index)
    r = backtest_pair(opens, closes, position, 1.5, 100_000)
    assert r.trades.empty
    assert (r.value == 100_000).all()


def test_open_trade_at_end_is_marked_to_market(example):
    opens, closes, _ = example
    position = pd.Series([1, 1, 1, 1, 1], index=opens.index)
    r = backtest_pair(opens, closes, position, 1.5, 100_000)
    t = r.trades.iloc[0]
    assert t["status"] == "open" and t["reason"] == "open_at_end"
    assert t["pnl"] == pytest.approx(r.value.iloc[-1] - 100_000)
    assert pd.isna(t["exit_date"])


def test_signal_start_begins_flat():
    pair = make_cointegrated_pair(seed=42, n_days=400)
    cfg = PairsConfig(zscore_window=20)
    full = run_pairs_strategy(pair["A"], pair["B"], 10.0, 1.5, cfg)
    # a date where the full run is mid-trade (long) but z is NOT an entry signal
    mid = full.position[(full.position == 1) & (full.zscore > -2.0) & (full.zscore < 0)].index[0]
    sliced = run_pairs_strategy(pair["A"], pair["B"], 10.0, 1.5, cfg, signal_start=mid)
    assert sliced.position.index[0] == mid
    assert sliced.position.iloc[0] == 0          # does not inherit the open position
    assert not np.isnan(sliced.zscore.iloc[0])   # warmed up from earlier data
    pd.testing.assert_series_equal(sliced.zscore, full.zscore.loc[mid:])


# ---------------------------------------------------------------- daily series

def test_returns_and_drawdown_columns():
    idx = pd.bdate_range("2024-01-01", periods=4)
    opens = pd.DataFrame({"X": [100.0, 100, 100, 100]}, index=idx)
    closes = pd.DataFrame({"X": [100.0, 110, 99, 121]}, index=idx)
    signals = pd.DataFrame({"X": [1, 1, 1, 1]}, index=idx)
    r = backtest_sleeves(opens, closes, signals, 1_000, config=NO_COSTS)
    # buys 10 shares at the D2 open (100); value = 1000, 1100, 990, 1210
    np.testing.assert_allclose(r.value, [1000, 1100, 990, 1210])
    np.testing.assert_allclose(r.returns, [0.0, 0.1, -0.1, 1210 / 990 - 1])
    np.testing.assert_allclose(r.daily["drawdown"], [0.0, 0.0, 990 / 1100 - 1, 0.0])
    np.testing.assert_allclose(r.daily["gross_exposure"], [0, 1100, 990, 1210])
    assert r.daily["turnover"].tolist() == [0, 1000, 0, 0]


# ---------------------------------------------------------------- sleeves (momentum / buy-and-hold)

def test_sleeve_buys_with_all_cash_and_sells_everything():
    idx = pd.bdate_range("2024-01-01", periods=5)
    opens = pd.DataFrame({"X": [50.0, 50, 52, 55, 54], "Y": [20.0, 20, 20, 20, 20]}, index=idx)
    closes = pd.DataFrame({"X": [50.0, 51, 54, 56, 53], "Y": [20.0, 20, 20, 20, 20]}, index=idx)
    signals = pd.DataFrame({"X": [1, 1, 0, 0, 0], "Y": [0, 0, 0, 0, 0]}, index=idx)
    r = backtest_sleeves(opens, closes, signals, 10_000)
    # X sleeve has 5,000. Buy at D2 open 50: n = 5000 / (50 * 1.001) = 99.9001 shares, cost = 4.995
    n = 5_000 / (50 * 1.001)
    assert r.positions["X:X"].iloc[1] == pytest.approx(n)
    assert r.daily["transaction_costs"].iloc[1] == pytest.approx(0.001 * n * 50)
    # Sell at D4 open 55 (signal off at D3 close): proceeds n*55, cost 0.001*n*55
    final_x = n * 55 * (1 - 0.001)
    assert r.value.iloc[-1] == pytest.approx(final_x + 5_000)  # Y sleeve stayed in cash
    assert len(r.trades) == 1
    assert r.trades["pnl"].iloc[0] == pytest.approx(final_x - 5_000)


def test_buy_and_hold_buys_at_second_open_and_holds():
    idx = pd.bdate_range("2024-01-01", periods=4)
    opens = pd.DataFrame({"SPY": [400.0, 401, 405, 410]}, index=idx)
    closes = pd.DataFrame({"SPY": [400.0, 404, 408, 412]}, index=idx)
    r = backtest_sleeves(opens, closes, pd.DataFrame({"SPY": 1}, index=idx), 100_000)
    n = 100_000 / (401 * 1.001)
    assert r.positions["SPY:SPY"].tolist() == pytest.approx([0, n, n, n])
    assert r.value.iloc[-1] == pytest.approx(n * 412)
    assert r.trades["status"].tolist() == ["open"]


# ---------------------------------------------------------------- portfolio of pairs

def two_pair_prices():
    idx = pd.bdate_range("2024-01-01", periods=5)
    opens = pd.DataFrame({"A": [100.0] * 5, "B": [50.0] * 5, "C": [30.0] * 5, "D": [10.0] * 5}, index=idx)
    closes = opens.copy()
    closes.loc[idx[2]:, "A"] = 105.0
    return opens, closes, idx


def test_portfolio_splits_capital_equally_and_sums():
    opens, closes, idx = two_pair_prices()
    p1 = PairInput("A", "B", 1.0, pd.Series([1, 1, 1, 0, 0], index=idx))
    p2 = PairInput("C", "D", 2.0, pd.Series([0, -1, -1, 0, 0], index=idx))
    port = backtest_pairs_portfolio([p1, p2], opens, closes, 100_000)
    s1 = backtest_pair(opens[["A", "B"]], closes[["A", "B"]], p1.position, 1.0, 50_000)
    s2 = backtest_pair(opens[["C", "D"]], closes[["C", "D"]], p2.position, 2.0, 50_000)
    pd.testing.assert_series_equal(port.value, s1.value + s2.value, check_names=False)
    assert port.initial_capital == 100_000
    assert port.skipped_pairs == []
    assert set(port.trades["book"]) == {"A/B", "C/D"}
    assert list(port.positions.columns) == ["A/B:A", "A/B:B", "C/D:C", "C/D:D"]


def test_portfolio_skips_negative_beta_pair(caplog):
    opens, closes, idx = two_pair_prices()
    good = PairInput("A", "B", 1.0, pd.Series([1, 1, 0, 0, 0], index=idx))
    bad = PairInput("C", "D", -0.5, pd.Series([1, 1, 0, 0, 0], index=idx))
    with caplog.at_level(logging.WARNING):
        port = backtest_pairs_portfolio([good, bad], opens, closes, 100_000)
    assert "C/D" in caplog.text and "skipping" in caplog.text
    assert port.skipped_pairs == [{"pair": "C/D", "beta": -0.5}]
    alone = backtest_pair(opens[["A", "B"]], closes[["A", "B"]], good.position, 1.0, 100_000)
    pd.testing.assert_series_equal(port.value, alone.value, check_names=False)  # all capital to the good pair


# ---------------------------------------------------------------- invalid inputs

def test_invalid_inputs_raise(example):
    opens, closes, position = example
    with pytest.raises(ValueError, match="beta"):
        backtest_pair(opens, closes, position, beta=0.0, initial_capital=100_000)
    with pytest.raises(ValueError, match="initial_capital"):
        backtest_pair(opens, closes, position, 1.5, 0)
    with pytest.raises(ValueError, match="pass through 0"):
        backtest_pair(opens, closes, pd.Series([1, -1, 0, 0, 0], index=opens.index), 1.5, 100_000)
    with pytest.raises(ValueError, match="only"):
        backtest_pair(opens, closes, pd.Series([2, 0, 0, 0, 0], index=opens.index), 1.5, 100_000)
    with pytest.raises(ValueError, match="same dates"):
        backtest_pair(opens, closes, position.iloc[1:], 1.5, 100_000)
    nan_closes = closes.copy()
    nan_closes.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        backtest_pair(opens, nan_closes, position, 1.5, 100_000)
    with pytest.raises(ValueError, match="identical"):
        backtest_pair(opens.iloc[1:], closes, position, 1.5, 100_000)
    with pytest.raises(ValueError, match="No pair"):
        backtest_pairs_portfolio([PairInput("A", "B", -1.0, position)], opens, closes, 100_000)


def test_combine_requires_same_dates(example):
    opens, closes, position = example
    r1 = backtest_pair(opens, closes, position, 1.5, 100_000)
    r2 = backtest_pair(opens.iloc[1:], closes.iloc[1:], position.iloc[1:], 1.5, 100_000)
    with pytest.raises(ValueError, match="same dates"):
        combine_results([r1, r2])
