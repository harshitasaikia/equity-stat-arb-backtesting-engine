"""Tests for src/strategies.py."""

import numpy as np
import pandas as pd
import pytest

from config.settings import MomentumConfig, PairsConfig
from src.strategies import (
    EVENT_COLUMNS,
    EVENT_ENTRY,
    EVENT_EXIT_MEAN_REVERSION,
    EVENT_EXIT_STOP,
    buy_and_hold_weights,
    generate_pairs_signals,
    momentum_signals,
    momentum_target_weights,
    run_pairs_strategy,
)
from src.synthetic import make_cointegrated_pair

NAN = float("nan")


def zs(values):
    return pd.Series(values, index=pd.bdate_range("2023-01-02", periods=len(values)), dtype=float)


def run(values, **cfg):
    return generate_pairs_signals(zs(values), PairsConfig(**cfg) if cfg else None)


def reasons(result):
    return result.events["reason"].tolist()


# ---------------------------------------------------------------- state machine: basics

def test_long_entry_hold_and_exit_at_zero():
    r = run([0.0, -1.0, -2.5, -1.5, -0.5, 0.0, 1.0])
    assert r.position.tolist() == [0, 0, 1, 1, 1, 0, 0]
    assert reasons(r) == [EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION]
    assert r.events["date"].tolist() == [r.position.index[2], r.position.index[5]]
    assert r.events["direction"].tolist() == [1, 1]
    assert r.events["zscore"].tolist() == [-2.5, 0.0]


def test_short_entry_and_exit():
    r = run([0.0, 2.5, 1.0, 0.2, -0.1])
    assert r.position.tolist() == [0, -1, -1, -1, 0]
    assert reasons(r) == [EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION]
    assert r.events["direction"].tolist() == [-1, -1]


def test_thresholds_are_strict_for_entry_and_stop():
    # z exactly -2.0 does not enter (needs z < -2); exactly -4.0 does not stop (needs z < -4)
    assert run([-2.0, -2.0]).position.tolist() == [0, 0]
    r = run([-2.5, -4.0, -3.0])
    assert r.position.tolist() == [1, 1, 1]
    assert reasons(r) == [EVENT_ENTRY]


def test_no_duplicate_entries_while_signal_persists():
    r = run([-2.5, -2.6, -3.0, -2.2, -3.5, -1.0])
    assert r.position.tolist() == [1, 1, 1, 1, 1, 1]
    assert reasons(r) == [EVENT_ENTRY]


# ---------------------------------------------------------------- state machine: stop-loss

def test_stop_loss_then_no_reentry_until_back_inside_entry_band():
    z = [0.0, -2.5, -3.0, -4.5, -3.0, -2.5, -1.9, -2.2, 0.0]
    r = run(z)
    #            idx: 0  1  2  3  4  5  6  7  8
    assert r.position.tolist() == [0, 1, 1, 0, 0, 0, 0, 1, 0]
    assert reasons(r) == [EVENT_ENTRY, EVENT_EXIT_STOP, EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION]
    # days 4 and 5 (z = -3.0, -2.5) would be entries if not blocked
    stop_date = r.events.loc[1, "date"]
    assert stop_date == r.position.index[3]


def test_walkthrough_example():
    """The 18-day example used in the Step 5 explanation."""
    z = [-0.8, -2.3, -2.9, -1.4, 0.2, 1.1, 2.6, 1.7, -0.3,
         -2.4, -3.6, -4.3, -3.1, -2.2, -1.5, -2.6, -0.9, 0.4]
    r = run(z)
    assert r.position.tolist() == [0, 1, 1, 1, 0, 0, -1, -1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0]
    assert reasons(r) == [
        EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION,   # long:  day 2 -> day 5
        EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION,   # short: day 7 -> day 9
        EVENT_ENTRY, EVENT_EXIT_STOP,             # long:  day 10 -> stopped day 12
        EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION,   # long:  day 16 -> day 18
    ]


def test_short_stop_loss():
    r = run([2.5, 4.1, 3.0, 1.5, 2.5])
    assert r.position.tolist() == [-1, 0, 0, 0, -1]
    assert reasons(r) == [EVENT_ENTRY, EVENT_EXIT_STOP, EVENT_ENTRY]


def test_block_releases_only_below_entry_not_at_it():
    # After the stop, |z| = 2.0 exactly is NOT "below 2", so still blocked.
    r = run([-2.5, -4.5, -2.0, -2.5, -1.0, -2.5])
    assert r.position.tolist() == [1, 0, 0, 0, 0, 1]


def test_block_cleared_by_opposite_side_crossing():
    # Blocked after a long stop; z swings through 0 (|z| < 2), then a short entry is allowed.
    r = run([-2.5, -4.5, 0.5, 2.5])
    assert r.position.tolist() == [1, 0, 0, -1]


# ---------------------------------------------------------------- state machine: design choices

def test_no_entry_beyond_stop_level():
    r = run([-5.0, -4.5, -3.0])
    assert r.position.tolist() == [0, 0, 1]  # enters only once |z| <= 4


def test_no_same_day_flip_from_long_to_short():
    r = run([-2.5, 3.0, 3.0])
    assert r.position.tolist() == [1, 0, -1]
    assert reasons(r) == [EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION, EVENT_ENTRY]


def test_favourable_overshoot_is_mean_reversion_exit_not_stop():
    r = run([-2.5, 4.5, 4.5, 3.0])
    assert reasons(r)[1] == EVENT_EXIT_MEAN_REVERSION
    # not blocked, but z = 4.5 is beyond the stop level, so no entry until z = 3.0
    assert r.position.tolist() == [1, 0, 0, -1]


def test_nan_z_no_entry_and_position_held():
    r = run([NAN, NAN, -2.5, NAN, NAN, 0.1])
    assert r.position.tolist() == [0, 0, 1, 1, 1, 0]
    assert reasons(r) == [EVENT_ENTRY, EVENT_EXIT_MEAN_REVERSION]


def test_open_position_at_end_has_no_exit_event():
    r = run([0.0, -2.5, -1.0])
    assert r.position.iloc[-1] == 1
    assert reasons(r) == [EVENT_ENTRY]


def test_custom_thresholds():
    r = run([-1.2, -0.4, -0.2], entry_z=1.0, exit_z=0.5, stop_z=3.0)
    # enter below -1.0, exit once z >= -0.5
    assert r.position.tolist() == [1, 0, 0]


def test_every_position_change_has_exactly_one_event():
    rng = np.random.default_rng(3)
    z = np.cumsum(rng.normal(0, 0.7, 500))
    z = (z - z.mean()) / z.std() * 2.5   # wander roughly between -5 and +5
    r = run(list(z))
    changes = int((r.position.diff().fillna(r.position.iloc[0]) != 0).sum())
    assert changes == len(r.events)
    assert set(r.position.unique()) <= {-1, 0, 1}
    # Valid transitions only: never jump directly between +1 and -1.
    assert (r.position.diff().abs().dropna() <= 1).all()
    # Events alternate entry -> exit -> entry ...
    is_entry = (r.events["reason"] == EVENT_ENTRY).tolist()
    assert is_entry == [i % 2 == 0 for i in range(len(is_entry))]


def test_events_frame_has_columns_even_when_empty():
    r = run([0.0, 0.5, -0.5])
    assert list(r.events.columns) == EVENT_COLUMNS
    assert r.events.empty
    assert r.position.dtype.kind == "i"


# ---------------------------------------------------------------- run_pairs_strategy + look-ahead

@pytest.fixture(scope="module")
def pair():
    return make_cointegrated_pair(seed=42, n_days=600)


def test_run_pairs_strategy_pieces_are_consistent(pair):
    cfg = PairsConfig(zscore_window=20)
    res = run_pairs_strategy(pair["A"], pair["B"], alpha=10.0, beta=1.5, config=cfg)
    np.testing.assert_allclose(res.spread, pair["A"] - 10.0 - 1.5 * pair["B"])
    assert res.zscore.iloc[:19].isna().all()       # warm-up
    assert (res.position.iloc[:19] == 0).all()     # no trading before z exists
    assert len(res.events) > 0                     # this mean-reverting spread does trade


def test_lookahead_future_prices_do_not_change_past_signals(pair):
    """Look-ahead test 1: changing prices after day t leaves signals on/before t unchanged."""
    cfg = PairsConfig(zscore_window=20)
    t = 300
    altered = pair.copy()
    altered.iloc[t + 1:, 0] *= 1.3   # wreck A after day t
    altered.iloc[t + 1:, 1] *= 0.7   # and B
    base = run_pairs_strategy(pair["A"], pair["B"], 10.0, 1.5, cfg)
    alt = run_pairs_strategy(altered["A"], altered["B"], 10.0, 1.5, cfg)

    pd.testing.assert_series_equal(base.position.iloc[: t + 1], alt.position.iloc[: t + 1])
    pd.testing.assert_series_equal(base.zscore.iloc[: t + 1], alt.zscore.iloc[: t + 1])
    cutoff = pair.index[t]
    pd.testing.assert_frame_equal(
        base.events[base.events["date"] <= cutoff], alt.events[alt.events["date"] <= cutoff]
    )


def test_invalid_thresholds_raise():
    with pytest.raises(ValueError, match="entry_z"):
        PairsConfig(entry_z=0.0, exit_z=0.0)
    with pytest.raises(ValueError, match="zscore_window"):
        PairsConfig(zscore_window=1)


def test_invalid_zscore_input_raises():
    with pytest.raises(TypeError):
        generate_pairs_signals([0.0, -2.5])
    with pytest.raises(ValueError, match="empty"):
        generate_pairs_signals(pd.Series(dtype=float))


# ---------------------------------------------------------------- momentum and buy-and-hold

@pytest.fixture
def mom_prices():
    idx = pd.bdate_range("2023-01-02", periods=6)
    return pd.DataFrame(
        {
            "UP": [100, 101, 102, 103, 104, 105],
            "DOWN": [100, 99, 98, 97, 96, 95],
            "TURN": [100, 98, 97, 99, 101, 100],
        },
        index=idx,
        dtype=float,
    )


def test_momentum_signals_hand_calculated(mom_prices):
    s = momentum_signals(mom_prices, MomentumConfig(lookback=2))
    # Warm-up (first 2 rows) -> 0.
    # TURN 2-day returns from row 2: 97/100-1<0, 99/98-1>0, 101/97-1>0, 100/99-1>0
    assert s["UP"].tolist() == [0, 0, 1, 1, 1, 1]
    assert s["DOWN"].tolist() == [0, 0, 0, 0, 0, 0]
    assert s["TURN"].tolist() == [0, 0, 0, 1, 1, 1]


def test_momentum_flat_return_is_zero_signal():
    p = pd.DataFrame({"X": [100.0, 101.0, 100.0]}, index=pd.bdate_range("2023-01-02", periods=3))
    assert momentum_signals(p, MomentumConfig(lookback=2))["X"].tolist() == [0, 0, 0]


def test_momentum_weights_are_equal_sleeves_and_cash_not_redistributed(mom_prices):
    w = momentum_target_weights(momentum_signals(mom_prices, MomentumConfig(lookback=2)))
    assert w.iloc[-1].tolist() == pytest.approx([1 / 3, 0.0, 1 / 3])
    assert w.iloc[-1].sum() == pytest.approx(2 / 3)    # the DOWN sleeve stays in cash
    assert (w.sum(axis=1) <= 1 + 1e-12).all()
    assert (w >= 0).all().all()                         # long-only


def test_momentum_lookahead(mom_prices):
    t = 3
    altered = mom_prices.copy()
    altered.iloc[t + 1:] *= 0.5
    base = momentum_signals(mom_prices, MomentumConfig(lookback=2))
    alt = momentum_signals(altered, MomentumConfig(lookback=2))
    pd.testing.assert_frame_equal(base.iloc[: t + 1], alt.iloc[: t + 1])


def test_buy_and_hold_weights(mom_prices):
    w = buy_and_hold_weights(mom_prices[["UP"]])
    assert (w["UP"] == 1.0).all()
    assert buy_and_hold_weights(mom_prices).iloc[0].tolist() == pytest.approx([1 / 3] * 3)


def test_momentum_invalid_inputs(mom_prices):
    with pytest.raises(ValueError, match="lookback"):
        MomentumConfig(lookback=0)
    with pytest.raises(TypeError):
        momentum_signals(mom_prices["UP"])
    bad = mom_prices.copy()
    bad.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        momentum_signals(bad)
    with pytest.raises(ValueError, match="only 0 and 1"):
        momentum_target_weights(pd.DataFrame({"X": [0.5]}))
