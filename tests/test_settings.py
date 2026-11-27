"""Tests for config/settings.py defaults and validation."""

import dataclasses

import pytest

from config.settings import BacktestConfig, DataConfig, MomentumConfig, PairsConfig


def test_defaults_match_spec():
    data, pairs, bt = DataConfig(), PairsConfig(), BacktestConfig()
    assert data.candidate_pairs[0] == ("KO", "PEP")
    assert len(data.candidate_pairs) == 5
    assert data.benchmark == "SPY"
    assert (pairs.zscore_window, pairs.entry_z, pairs.exit_z, pairs.stop_z) == (60, 2.0, 0.0, 4.0)
    assert bt.initial_capital == 100_000.0
    assert bt.transaction_cost_rate == pytest.approx(0.001)          # 10 bp
    assert bt.daily_borrow_rate == pytest.approx(0.005 / 252)
    assert MomentumConfig().lookback == 60


def test_all_tickers_deduplicated():
    tickers = DataConfig().all_tickers()
    assert tickers == sorted(set(tickers))
    assert tickers.count("JPM") == 1  # JPM is in a pair and in the momentum universe
    assert "SPY" in tickers


def test_configs_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        PairsConfig().entry_z = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"zscore_window": 1},
        {"entry_z": 0.0, "exit_z": 0.0},   # entry must be > exit
        {"entry_z": 1.0, "exit_z": 1.5},
        {"stop_z": 2.0},                   # stop must be > entry
        {"exit_z": -0.5},
        {"significance": 0.0},
        {"min_pairs": 0},
        {"gross_exposure": 0.0},
    ],
)
def test_invalid_pairs_config_raises(kwargs):
    with pytest.raises(ValueError):
        PairsConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_pairs": ()},
        {"candidate_pairs": (("KO", "KO"),)},
        {"momentum_universe": ()},
        {"train_start": "2023-01-01", "train_end": "2015-01-01"},
        {"train_end": "2023-06-30"},                 # overlaps the test period
        {"test_end": "2022-01-01"},
    ],
)
def test_invalid_data_config_raises(kwargs):
    with pytest.raises(ValueError):
        DataConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"initial_capital": 0}, {"transaction_cost_bps": -1}, {"borrow_fee_annual": -0.01}],
)
def test_invalid_backtest_config_raises(kwargs):
    with pytest.raises(ValueError):
        BacktestConfig(**kwargs)
