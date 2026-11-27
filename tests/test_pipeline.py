"""End-to-end test of run_backtest.run_pipeline on the offline SYNTHETIC sample."""

import pandas as pd

from config.settings import BacktestConfig, DataConfig, MomentumConfig, PairsConfig
from run_backtest import build_report, run_pipeline
from src.data_loader import load_sample_prices
from src.data_validation import align_on_common_dates, price_panel


def test_pipeline_runs_end_to_end_on_synthetic_sample():
    data_cfg = DataConfig(
        candidate_pairs=(("SYN_COINT_A", "SYN_COINT_B"), ("SYN_INDEP_A", "SYN_INDEP_B")),
        momentum_universe=("SYN_MOM1", "SYN_MOM2", "SYN_MOM3", "SYN_MOM4", "SYN_MOM5"),
        benchmark="SYN_BENCH",
    )
    frames = align_on_common_dates(load_sample_prices(data_cfg.all_tickers()))
    open_px, close_px = price_panel(frames, "Open"), price_panel(frames, "Close")
    cfgs = (PairsConfig(), MomentumConfig(), BacktestConfig())

    res = run_pipeline(open_px, close_px, data_cfg, *cfgs)

    assert res.selection.loc[0, "pair"] == "SYN_COINT_A/SYN_COINT_B"
    assert res.selection.loc[0, "status"] == "passed"
    # periods do not overlap and start where configured
    assert res.in_sample.end < res.out_of_sample.start
    assert res.out_of_sample.start == pd.Timestamp("2023-01-02")
    # the exploratory synthetic pair has beta <= 0 and is reported as skipped
    assert [s["pair"] for s in res.in_sample.pairs.skipped_pairs] == ["SYN_INDEP_A/SYN_INDEP_B"]

    text = build_report(res, data_cfg, *cfgs)
    assert "Out-of-sample (test, genuine)" in text
    assert "SYN_INDEP_A/SYN_INDEP_B (beta" in text
