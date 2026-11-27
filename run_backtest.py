"""Command-line entry point: real-data backtest of pairs trading and momentum.

Usage (from the project root):
    python run_backtest.py              # uses cached downloads when present
    python run_backtest.py --no-cache   # force fresh downloads from Yahoo

What it does, in order:
    1. Downloads (or loads cached) adjusted daily prices for every ticker,
       drops invalid rows (logged), and aligns all tickers on common dates.
    2. Runs the pre-decided pair-selection rule on TRAINING data only.
    3. Backtests the selected pairs and momentum (vs SPY buy-and-hold)
       separately on the training period (in-sample) and the test period
       (out-of-sample), each starting flat with the full initial capital.
    4. Prints the report and writes CSVs to results/.

All parameters come from config/settings.py. Nothing here is tuned.
This module only orchestrates; all calculations live in src/.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from config.settings import (
    RESULTS_DIR,
    BacktestConfig,
    DataConfig,
    MomentumConfig,
    PairsConfig,
)
from src.backtester import BacktestResult, PairInput, backtest_pairs_portfolio, backtest_sleeves
from src.cointegration import PairAnalysis, select_pairs
from src.data_loader import DataDownloadError, load_prices, load_sample_prices
from src.data_validation import DataValidationError, align_on_common_dates, price_panel
from src.indicators import simple_returns
from src.metrics import compute_metrics, daily_risk_free, in_out_sample_table
from src.strategies import PairsStrategyResult, momentum_signals, run_pairs_strategy

logger = logging.getLogger("run_backtest")
report = logging.getLogger("report")  # the human-readable report (stdout + report.txt)


# ---------------------------------------------------------------------------
# Pipeline (reusable by the dashboard)
# ---------------------------------------------------------------------------

@dataclass
class PeriodResults:
    """Backtests for one period (in-sample or out-of-sample)."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    pairs: BacktestResult
    pair_strategies: dict[str, PairsStrategyResult]
    momentum: BacktestResult
    spy: BacktestResult
    spy_returns: pd.Series


@dataclass
class PipelineResults:
    selection: pd.DataFrame
    analyses: dict[str, PairAnalysis]
    in_sample: PeriodResults
    out_of_sample: PeriodResults
    close: pd.DataFrame
    open: pd.DataFrame
    dropped_invalid: dict[str, list[pd.Timestamp]] = field(default_factory=dict)
    dropped_alignment: dict[str, int] = field(default_factory=dict)


def load_market_data(data_cfg: DataConfig, use_cache: bool = True):
    """Download/load, clean and align prices for every ticker the run needs.

    Returns:
        (open panel, close panel, dropped_invalid {ticker: dates},
         dropped_alignment {ticker: rows removed by date alignment})
    """
    loaded = load_prices(data_cfg.all_tickers(), data_cfg.train_start, data_cfg.test_end, use_cache=use_cache)
    rows_before = {t: len(df) for t, df in loaded.frames.items()}
    aligned = align_on_common_dates(loaded.frames)
    dropped_alignment = {t: rows_before[t] - len(df) for t, df in aligned.items()}
    return price_panel(aligned, "Open"), price_panel(aligned, "Close"), loaded.dropped_dates, dropped_alignment


def load_sample_market_data(data_cfg: DataConfig):
    """Same output shape as load_market_data, but from the offline SYNTHETIC sample."""
    frames = load_sample_prices(data_cfg.all_tickers())
    rows_before = {t: len(df) for t, df in frames.items()}
    aligned = align_on_common_dates(frames)
    dropped_alignment = {t: rows_before[t] - len(df) for t, df in aligned.items()}
    return price_panel(aligned, "Open"), price_panel(aligned, "Close"), {t: [] for t in frames}, dropped_alignment


def _run_period(
    name: str,
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    selection: pd.DataFrame,
    data_cfg: DataConfig,
    pairs_cfg: PairsConfig,
    mom_cfg: MomentumConfig,
    bt_cfg: BacktestConfig,
) -> PeriodResults:
    """Backtest pairs, momentum and SPY buy-and-hold over [start, end].

    Indicators (z-score, momentum) are computed on all data up to ``end`` so
    their rolling windows use only PAST prices; positions start flat on the
    first day of the window.
    """
    history_close = close_px.loc[:end]
    window_close = history_close.loc[start:]
    window_open = open_px.loc[window_close.index[0]: window_close.index[-1]]
    w_start, w_end = window_close.index[0], window_close.index[-1]

    # ---- pairs ----
    pair_inputs, strategies = [], {}
    for _, row in selection[selection["selected"]].iterrows():
        strat = run_pairs_strategy(
            history_close[row["ticker_a"]], history_close[row["ticker_b"]],
            row["alpha"], row["beta"], pairs_cfg, signal_start=w_start,
        )
        strategies[row["pair"]] = strat
        pair_inputs.append(PairInput(row["ticker_a"], row["ticker_b"], row["beta"], strat.position, strat.events))
    pairs_result = backtest_pairs_portfolio(
        pair_inputs, window_open, window_close, bt_cfg.initial_capital, bt_cfg, pairs_cfg.gross_exposure
    )

    # ---- momentum and SPY buy-and-hold ----
    universe = list(data_cfg.momentum_universe)
    signals = momentum_signals(history_close[universe], mom_cfg).loc[w_start:]
    momentum = backtest_sleeves(
        window_open[universe], window_close[universe], signals, bt_cfg.initial_capital, bt_cfg, label="momentum"
    )
    bench = data_cfg.benchmark
    spy = backtest_sleeves(
        window_open[[bench]], window_close[[bench]],
        pd.DataFrame(1, index=window_close.index, columns=[bench]),
        bt_cfg.initial_capital, bt_cfg, label=f"{bench} buy-and-hold",
    )
    # Benchmark daily returns for beta/correlation (first day uses the previous close: past data).
    # On the very first day of the downloaded data there is no previous close, so that one
    # return is NaN and is dropped; metrics compare on common dates only.
    spy_returns = simple_returns(history_close[bench]).loc[w_start:].dropna()

    return PeriodResults(name, w_start, w_end, pairs_result, strategies, momentum, spy, spy_returns)


def run_pipeline(
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    data_cfg: DataConfig,
    pairs_cfg: PairsConfig,
    mom_cfg: MomentumConfig,
    bt_cfg: BacktestConfig,
) -> PipelineResults:
    """Pair selection on training data, then in-sample and out-of-sample backtests."""
    selection, analyses = select_pairs(
        close_px, data_cfg.candidate_pairs, data_cfg.train_start, data_cfg.train_end,
        pairs_cfg.significance, pairs_cfg.min_pairs,
    )
    common = dict(selection=selection, data_cfg=data_cfg, pairs_cfg=pairs_cfg, mom_cfg=mom_cfg, bt_cfg=bt_cfg)
    in_sample = _run_period(
        "in-sample", open_px, close_px,
        pd.Timestamp(data_cfg.train_start), pd.Timestamp(data_cfg.train_end), **common,
    )
    out_of_sample = _run_period(
        "out-of-sample", open_px, close_px,
        pd.Timestamp(data_cfg.test_start), None if data_cfg.test_end is None else pd.Timestamp(data_cfg.test_end),
        **common,
    )
    return PipelineResults(selection, analyses, in_sample, out_of_sample, close_px, open_px)


# ---------------------------------------------------------------------------
# Metric tables (shared by the CLI report and the dashboard)
# ---------------------------------------------------------------------------

def pairs_metrics_table(res: PipelineResults, rf_annual: float) -> pd.DataFrame:
    """Pairs portfolio metrics: in-sample and out-of-sample columns."""
    ins, oos = res.in_sample, res.out_of_sample
    return in_out_sample_table(ins.pairs, oos.pairs, ins.spy_returns, oos.spy_returns, rf_annual)


def momentum_metrics_table(res: PipelineResults, benchmark: str, rf_annual: float) -> pd.DataFrame:
    """Momentum vs benchmark buy-and-hold, four columns (period x strategy)."""
    ins, oos = res.in_sample, res.out_of_sample
    mom = in_out_sample_table(ins.momentum, oos.momentum, ins.spy_returns, oos.spy_returns, rf_annual)
    spy = in_out_sample_table(ins.spy, oos.spy, ins.spy_returns, oos.spy_returns, rf_annual)
    combined = pd.concat({"Momentum": mom, benchmark: spy}, axis=1)
    combined = combined.swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    combined.columns = [f"{a.split(' (')[0]} | {b}" for a, b in combined.columns]
    return combined


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------

PERCENT_ROWS = {"Total return", "CAGR", "Annualized volatility", "Max drawdown",
                "Win rate (completed trades)", "Alpha (daily)", "Alpha (annualized, daily x 252)"}
DOLLAR_ROWS = {"Total transaction costs ($)", "Total borrow costs ($)"}
INT_ROWS = {"Trading days", "Completed trades", "Open trades at end"}


def _fmt(metric: str, value) -> str:
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "n/a"
    if metric in PERCENT_ROWS:
        return f"{value * 100:.4f}%" if metric == "Alpha (daily)" else f"{value * 100:.2f}%"
    if metric in DOLLAR_ROWS:
        return f"${value:,.2f}"
    if metric in INT_ROWS:
        return f"{int(value):d}"
    return f"{value:.2f}"


def format_metrics_frame(table: pd.DataFrame) -> pd.DataFrame:
    """Metrics table with every value formatted as display text (%, $, counts, ratios)."""
    formatted = table.copy().astype(object)
    for metric in table.index:
        formatted.loc[metric] = [_fmt(metric, v) for v in table.loc[metric]]
    return formatted


def format_metrics_table(table: pd.DataFrame) -> str:
    return format_metrics_frame(table).to_string()


def format_selection_table(selection: pd.DataFrame) -> str:
    cols = ["rank", "pair", "correlation", "eg_statistic", "eg_pvalue", "eg_crit_5pct",
            "beta", "r_squared", "half_life", "adf_pvalue", "status"]
    t = selection[cols].copy()
    t["correlation"] = t["correlation"].map("{:.3f}".format)
    t["eg_statistic"] = t["eg_statistic"].map("{:.3f}".format)
    t["eg_pvalue"] = t["eg_pvalue"].map("{:.4f}".format)
    t["eg_crit_5pct"] = t["eg_crit_5pct"].map("{:.3f}".format)
    t["beta"] = t["beta"].map("{:.4f}".format)
    t["r_squared"] = t["r_squared"].map("{:.3f}".format)
    t["half_life"] = t["half_life"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}d")
    t["adf_pvalue"] = t["adf_pvalue"].map("{:.4f}".format)
    return t.to_string(index=False)


def per_pair_summary(period: PeriodResults) -> str:
    trades = period.pairs.trades
    if trades.empty:
        return "  (no trades)"
    lines = []
    for book, t in trades.groupby("book", sort=False):
        closed = t[t["status"] == "closed"]
        reasons = t["reason"].value_counts().to_dict()
        lines.append(
            f"  {book}: {len(closed)} completed, {int((t['status'] == 'open').sum())} open, "
            f"P&L ${t['pnl'].sum():,.2f}, exits {reasons}"
        )
    return "\n".join(lines)


def build_report(res: PipelineResults, data_cfg: DataConfig, pairs_cfg: PairsConfig,
                 mom_cfg: MomentumConfig, bt_cfg: BacktestConfig) -> str:
    ins, oos = res.in_sample, res.out_of_sample
    rf = bt_cfg.risk_free_rate_annual
    out: list[str] = []
    add = out.append
    bar = "=" * 100

    add(bar)
    add("EQUITY STAT-ARB BACKTEST REPORT (real Yahoo Finance data, adjusted prices)")
    add(f"Run date: {datetime.now():%Y-%m-%d %H:%M}")
    add(bar)
    add(f"Data: {res.close.index[0]:%Y-%m-%d} to {res.close.index[-1]:%Y-%m-%d}, "
        f"{len(res.close)} common trading days, {res.close.shape[1]} tickers")
    add(f"In-sample (training):    {ins.start:%Y-%m-%d} to {ins.end:%Y-%m-%d} ({len(ins.pairs.daily)} days)")
    add(f"Out-of-sample (test):    {oos.start:%Y-%m-%d} to {oos.end:%Y-%m-%d} ({len(oos.pairs.daily)} days)")
    add(f"Capital ${bt_cfg.initial_capital:,.0f} | costs {bt_cfg.transaction_cost_bps:g} bp per leg | "
        f"borrow {bt_cfg.borrow_fee_annual:.2%}/yr | risk-free {rf:.2%}/yr | cash interest 0%")
    add(f"Pairs: z window {pairs_cfg.zscore_window}, entry +/-{pairs_cfg.entry_z:g}, exit {pairs_cfg.exit_z:g}, "
        f"stop +/-{pairs_cfg.stop_z:g}, EG significance {pairs_cfg.significance:g} | momentum lookback {mom_cfg.lookback}")

    add("")
    add("DATA QUALITY")
    total_invalid = sum(len(d) for d in res.dropped_invalid.values())
    add(f"  Rows dropped for invalid (NaN / non-positive) prices: {total_invalid}")
    for t, dates in res.dropped_invalid.items():
        if dates:
            add(f"    {t}: {', '.join(f'{d:%Y-%m-%d}' for d in dates)}")
    total_align = sum(res.dropped_alignment.values())
    add(f"  Rows dropped by date alignment (dates not shared by all tickers): {total_align}")
    for t, n in res.dropped_alignment.items():
        if n:
            add(f"    {t}: {n}")

    add("")
    add("PAIR SELECTION (Engle-Granger, A regressed on B, training data only)")
    add(format_selection_table(res.selection))
    passed = res.selection.loc[res.selection["status"] == "passed", "pair"].tolist()
    add(f"  Passed p < {pairs_cfg.significance:g}: {passed if passed else 'NONE'}")
    sel = res.selection
    exploratory = sel.loc[(sel["status"] != "passed") & sel["selected"], "pair"].tolist()
    if exploratory:
        add(f"  Traded as 'failed cointegration threshold: exploratory': {exploratory}")
    skipped = ins.pairs.skipped_pairs
    skipped_text = ", ".join("{} (beta {:.4f})".format(s["pair"], s["beta"]) for s in skipped) or "none"
    add(f"  Skipped for hedge ratio beta <= 0: {skipped_text}")
    add(f"  Note: {len(res.selection)} pairs tested at 5% -> real chance of at least one false positive.")

    add("")
    add("PAIRS PORTFOLIO (equal capital per traded pair)")
    add(f"  Benchmark: cash at the risk-free rate ({rf:.2%}/yr). Over the test period cash would return "
        f"{(1 + daily_risk_free(rf)) ** len(oos.pairs.daily) - 1:.2%}. Beta/correlation are vs "
        f"{data_cfg.benchmark}.")
    add(format_metrics_table(pairs_metrics_table(res, rf)))
    add("  Only the OUT-OF-SAMPLE column is a genuine test; pairs and hedge ratios were fitted in-sample.")
    add("  Per pair, in-sample:")
    add(per_pair_summary(ins))
    add("  Per pair, out-of-sample:")
    add(per_pair_summary(oos))

    add("")
    add(f"MOMENTUM (1/N sleeves over {', '.join(data_cfg.momentum_universe)}) vs {data_cfg.benchmark} BUY-AND-HOLD")
    add(format_metrics_table(momentum_metrics_table(res, data_cfg.benchmark, rf)))
    add("  Only the OUT-OF-SAMPLE columns are a genuine test. Note: the momentum universe was chosen with")
    add("  hindsight (selection bias), so even out-of-sample momentum results are optimistic.")

    add("")
    add("NOTES")
    add("  - Signals at the close of day t execute at the open of day t+1; positions are marked at the close.")
    add("  - Each period starts flat with the full capital. Indicators need warm-up (60 days), so the first")
    add("    ~3 months of the in-sample period have no pairs trades and momentum sits in cash.")
    add("  - Past performance does not predict future results; see README limitations.")
    add(bar)
    return "\n".join(out)


def save_results(res: PipelineResults, report_text: str, out_dir: Path = RESULTS_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, pd.DataFrame] = {"pair_selection.csv": res.selection}
    for period, tag in ((res.in_sample, "is"), (res.out_of_sample, "oos")):
        files[f"pairs_daily_{tag}.csv"] = period.pairs.daily
        files[f"pairs_positions_{tag}.csv"] = period.pairs.positions
        files[f"pairs_trades_{tag}.csv"] = period.pairs.trades
        files[f"momentum_daily_{tag}.csv"] = period.momentum.daily
        files[f"momentum_trades_{tag}.csv"] = period.momentum.trades
        files[f"spy_daily_{tag}.csv"] = period.spy.daily
        for name, strat in period.pair_strategies.items():
            safe = name.replace("/", "_")
            files[f"pair_signals_{safe}_{tag}.csv"] = pd.DataFrame(
                {"spread": strat.spread, "zscore": strat.zscore, "position": strat.position}
            )
    dropped = [(t, d) for t, dates in res.dropped_invalid.items() for d in dates]
    files["dropped_rows.csv"] = pd.DataFrame(dropped, columns=["ticker", "date"])

    paths = []
    for name, df in files.items():
        path = out_dir / name
        df.to_csv(path)
        paths.append(path)
    report_path = out_dir / "report.txt"
    report_path.write_text(report_text + "\n")
    paths.append(report_path)
    return paths


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _setup_logging(level: str) -> None:
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    for noisy in ("yfinance", "peewee", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    report.addHandler(handler)
    report.setLevel(logging.INFO)
    report.propagate = False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the pairs and momentum backtests on real data.")
    parser.add_argument("--no-cache", action="store_true", help="force fresh downloads from Yahoo Finance")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    _setup_logging(args.log_level)

    data_cfg, pairs_cfg, mom_cfg, bt_cfg = DataConfig(), PairsConfig(), MomentumConfig(), BacktestConfig()
    try:
        open_px, close_px, dropped_invalid, dropped_alignment = load_market_data(data_cfg, use_cache=not args.no_cache)
    except (DataDownloadError, DataValidationError) as exc:
        logger.error("Could not load market data: %s", exc)
        return 1

    res = run_pipeline(open_px, close_px, data_cfg, pairs_cfg, mom_cfg, bt_cfg)
    res.dropped_invalid, res.dropped_alignment = dropped_invalid, dropped_alignment

    text = build_report(res, data_cfg, pairs_cfg, mom_cfg, bt_cfg)
    report.info(text)
    paths = save_results(res, text)
    logger.info("Wrote %d files to %s", len(paths), RESULTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
