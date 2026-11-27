"""Streamlit dashboard: UI only.

Run with:
    streamlit run app.py

Every number shown here comes from src/ (via run_backtest.run_pipeline and the
shared metric-table functions), so with default settings the dashboard shows
exactly the same results as `python run_backtest.py`. This file only collects
inputs, calls those functions and draws charts. It contains no calculations.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    SYNTHETIC_DATA_CONFIG,
    BacktestConfig,
    DataConfig,
    MomentumConfig,
    PairsConfig,
)
from run_backtest import (
    PipelineResults,
    format_metrics_frame,
    load_market_data,
    load_sample_market_data,
    momentum_metrics_table,
    pairs_metrics_table,
    run_pipeline,
)
from src.data_loader import DataDownloadError
from src.data_validation import DataValidationError
from src.indicators import normalize_to_base

LIVE = "Live data (Yahoo Finance)"
SYNTHETIC = "Offline synthetic sample (NOT real data)"

# Dark-mode categorical colours (validated for colour-blind separation on #191919).
BLUE, ORANGE, AQUA, VIOLET, RED = "#338ced", "#e76624", "#00a888", "#9887ef", "#eb6263"
GREY = "#9c9c9c"
SURFACE = "#191919"

st.set_page_config(page_title="Equity Stat-Arb Backtester", layout="wide")


# ---------------------------------------------------------------------------
# Cached data access (all calculations happen inside src/ / run_backtest)
# ---------------------------------------------------------------------------

def _data_config(source: str, train_start: str, train_end: str, test_start: str) -> DataConfig:
    base = SYNTHETIC_DATA_CONFIG if source == SYNTHETIC else DataConfig()
    return DataConfig(
        candidate_pairs=base.candidate_pairs,
        momentum_universe=base.momentum_universe,
        benchmark=base.benchmark,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=None,
    )


@st.cache_data(show_spinner="Loading prices...")
def get_prices(source: str, train_start: str, train_end: str, test_start: str):
    data_cfg = _data_config(source, train_start, train_end, test_start)
    if source == SYNTHETIC:
        return load_sample_market_data(data_cfg)
    return load_market_data(data_cfg)


@st.cache_data(show_spinner="Running pair selection and backtests...")
def get_results(
    source: str, train_start: str, train_end: str, test_start: str,
    window: int, entry_z: float, exit_z: float, stop_z: float,
    cost_bps: float, borrow_annual: float, rf_annual: float,
) -> PipelineResults:
    data_cfg = _data_config(source, train_start, train_end, test_start)
    pairs_cfg = PairsConfig(zscore_window=window, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)
    bt_cfg = BacktestConfig(
        transaction_cost_bps=cost_bps, borrow_fee_annual=borrow_annual, risk_free_rate_annual=rf_annual
    )
    open_px, close_px, dropped_invalid, dropped_alignment = get_prices(source, train_start, train_end, test_start)
    res = run_pipeline(open_px, close_px, data_cfg, pairs_cfg, MomentumConfig(), bt_cfg)
    res.dropped_invalid, res.dropped_alignment = dropped_invalid, dropped_alignment
    return res


# ---------------------------------------------------------------------------
# Small display helpers (formatting and charts only)
# ---------------------------------------------------------------------------

def _layout(fig: go.Figure, title: str, yaxis: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", title=title, height=height, hovermode="x unified",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, yaxis_title=yaxis,
        # Legend below the plot so it never collides with the title.
        legend=dict(orientation="h", yanchor="top", y=-0.15, x=0),
        margin=dict(l=60, r=90, t=50, b=90),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#333333", zeroline=False)
    return fig


def line_chart(series: dict[str, pd.Series], colors: list[str], title: str, yaxis: str,
               percent: bool = False) -> go.Figure:
    fig = go.Figure()
    for (name, s), color in zip(series.items(), colors):
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines", line=dict(color=color, width=2)))
    _layout(fig, title, yaxis)
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig


def zscore_chart(z: pd.Series, events: pd.DataFrame, pairs_cfg: PairsConfig, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=z.index, y=z.values, name="z-score", mode="lines", line=dict(color=BLUE, width=2)))
    levels = [
        (pairs_cfg.stop_z, f"stop +{pairs_cfg.stop_z:g}", "dot"),
        (pairs_cfg.entry_z, f"entry +{pairs_cfg.entry_z:g}", "dash"),
        (pairs_cfg.exit_z, f"exit {pairs_cfg.exit_z:g}" if pairs_cfg.exit_z else "exit 0", "solid"),
        *([(-pairs_cfg.exit_z, f"exit -{pairs_cfg.exit_z:g}", "solid")] if pairs_cfg.exit_z else []),
        (-pairs_cfg.entry_z, f"entry -{pairs_cfg.entry_z:g}", "dash"),
        (-pairs_cfg.stop_z, f"stop -{pairs_cfg.stop_z:g}", "dot"),
    ]
    for y, label, dash in levels:
        fig.add_hline(y=y, line=dict(color=GREY, width=1, dash=dash),
                      annotation_text=label, annotation_position="right", annotation_font_color=GREY)
    markers = [
        ("entry", "Entry (signal day)", "triangle-up", AQUA),
        ("exit_mean_reversion", "Exit: mean reversion", "circle", VIOLET),
        ("exit_stop", "Exit: stop-loss", "x", RED),
    ]
    for reason, name, symbol, color in markers:
        ev = events[events["reason"] == reason]
        if not ev.empty:
            fig.add_trace(go.Scatter(
                x=ev["date"], y=ev["zscore"], name=name, mode="markers",
                marker=dict(symbol=symbol, size=10, color=color, line=dict(color=SURFACE, width=2)),
            ))
    return _layout(fig, title, "z-score", height=420)


def show_metrics(table: pd.DataFrame) -> None:
    """Display a metrics table formatted exactly like the CLI report (same formatter)."""
    st.dataframe(format_metrics_frame(table), use_container_width=True)


def csv_button(label: str, df: pd.DataFrame, file_name: str) -> None:
    st.download_button(label, df.to_csv().encode("utf-8"), file_name=file_name, mime="text/csv")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Settings")
source = st.sidebar.radio("Data source", [LIVE, SYNTHETIC], key="source")
defaults = DataConfig()
train_start = st.sidebar.date_input("Training start", pd.Timestamp(defaults.train_start)).isoformat()
train_end = st.sidebar.date_input("Training end", pd.Timestamp(defaults.train_end)).isoformat()
test_start = st.sidebar.date_input("Test start (test runs to latest available)", pd.Timestamp(defaults.test_start)).isoformat()

st.sidebar.subheader("Pairs signal")
pdef = PairsConfig()
window = int(st.sidebar.number_input("Z-score window (days)", min_value=2, value=pdef.zscore_window, step=1))
entry_z = st.sidebar.number_input("Entry |z|", min_value=0.1, value=pdef.entry_z, step=0.1)
exit_z = st.sidebar.number_input("Exit |z|", min_value=0.0, value=pdef.exit_z, step=0.1)
stop_z = st.sidebar.number_input("Stop |z|", min_value=0.2, value=pdef.stop_z, step=0.1)

st.sidebar.subheader("Costs")
bdef = BacktestConfig()
cost_bps = st.sidebar.number_input("Transaction cost (bp per leg)", min_value=0.0, value=bdef.transaction_cost_bps, step=1.0)
borrow_pct = st.sidebar.number_input("Short borrow fee (% per year)", min_value=0.0, value=bdef.borrow_fee_annual * 100, step=0.1)
rf_pct = st.sidebar.number_input("Risk-free rate (% per year)", min_value=0.0, value=bdef.risk_free_rate_annual * 100, step=0.1)

period_label = st.sidebar.radio("Charts show", ["Out-of-sample (test)", "In-sample (training)"])

# ---------------------------------------------------------------------------
# Run (errors are shown, never hidden)
# ---------------------------------------------------------------------------

try:
    pairs_cfg = PairsConfig(zscore_window=window, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)
    res = get_results(source, train_start, train_end, test_start, window, entry_z, exit_z, stop_z,
                      cost_bps, borrow_pct / 100, rf_pct / 100)
except DataDownloadError as exc:
    st.error(f"Could not download data: {exc}\n\nSwitch the data source to the offline synthetic sample to run without internet.")
    st.stop()
except (DataValidationError, ValueError) as exc:
    st.error(f"Invalid settings or data: {exc}")
    st.stop()

data_cfg = _data_config(source, train_start, train_end, test_start)
rf = rf_pct / 100
period = res.out_of_sample if period_label.startswith("Out") else res.in_sample

st.title("Equity Statistical Arbitrage & Backtesting Engine")
if source == SYNTHETIC:
    st.warning("SYNTHETIC DATA: randomly generated prices with fixed seeds. These results say nothing about real markets.")
else:
    st.caption(
        f"Yahoo Finance adjusted prices, {res.close.index[0]:%Y-%m-%d} to {res.close.index[-1]:%Y-%m-%d}. "
        f"Rows dropped for invalid prices: {sum(len(d) for d in res.dropped_invalid.values())}; "
        f"by date alignment: {sum(res.dropped_alignment.values())}."
    )

tab_pairs, tab_mom, tab_method = st.tabs(["Pairs (flagship)", f"Momentum vs {data_cfg.benchmark}", "Methodology"])

# ---------------------------------------------------------------------------
# Tab 1: Pairs
# ---------------------------------------------------------------------------

with tab_pairs:
    st.subheader("Pair selection (training data only)")
    sel = res.selection
    st.dataframe(
        sel[["rank", "pair", "correlation", "eg_statistic", "eg_pvalue", "beta", "half_life", "status"]]
        .rename(columns={"correlation": "return corr.", "eg_statistic": "EG stat", "eg_pvalue": "EG p-value",
                         "half_life": "half-life (days)"}),
        use_container_width=True, hide_index=True,
        column_config={
            "return corr.": st.column_config.NumberColumn(format="%.3f"),
            "EG stat": st.column_config.NumberColumn(format="%.3f"),
            "EG p-value": st.column_config.NumberColumn(format="%.4f"),
            "beta": st.column_config.NumberColumn(format="%.4f"),
            "half-life (days)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    skipped = res.in_sample.pairs.skipped_pairs
    if skipped:
        st.warning("Not traded because hedge ratio beta <= 0: "
                   + ", ".join("{} (beta {:.4f})".format(s["pair"], s["beta"]) for s in skipped))
    st.caption(f"{len(sel)} pairs tested at the 5% level: there is a real chance of at least one false positive.")

    traded = [p for p in period.pair_strategies if p not in {s["pair"] for s in skipped}]
    pair_name = st.selectbox("Pair to chart", traded)
    strat = period.pair_strategies[pair_name]
    a, b = pair_name.split("/")

    left, right = st.columns(2)
    with left:
        prices = normalize_to_base(res.close.loc[period.start: period.end, [a, b]])
        st.plotly_chart(line_chart({a: prices[a], b: prices[b]}, [BLUE, ORANGE],
                                   f"{pair_name}: prices rebased to 100 ({period_label})", "rebased price"),
                        use_container_width=True)
    with right:
        st.plotly_chart(zscore_chart(strat.zscore, strat.events, pairs_cfg,
                                     f"{pair_name}: spread z-score and signals"), use_container_width=True)
    st.caption("Markers sit on the signal day (the close of day t); trades execute at the next day's open.")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(line_chart({"Pairs portfolio": period.pairs.daily["value"]}, [BLUE],
                                   f"Pairs portfolio value ($), {period_label}", "value ($)"),
                        use_container_width=True)
    with right:
        st.plotly_chart(line_chart({"Drawdown": period.pairs.daily["drawdown"]}, [BLUE],
                                   f"Pairs portfolio drawdown, {period_label}", "drawdown", percent=True),
                        use_container_width=True)

    st.subheader("Metrics: in-sample vs out-of-sample")
    st.caption("Only the out-of-sample column is a genuine test: pairs and hedge ratios were fitted in-sample. "
               f"Benchmark for this long-short strategy: cash at the risk-free rate ({rf:.2%}/yr); "
               f"beta and correlation are vs {data_cfg.benchmark}.")
    pairs_table = pairs_metrics_table(res, rf)
    show_metrics(pairs_table)

    st.subheader("Costs and trades")
    cost_rows = ["Total transaction costs ($)", "Total borrow costs ($)", "Annualized turnover (x capital)",
                 "Completed trades", "Open trades at end", "Win rate (completed trades)"]
    show_metrics(pairs_table.loc[cost_rows])
    st.markdown(f"**Trade log, {period_label}**")
    st.dataframe(period.pairs.trades, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        csv_button("Download pair selection (CSV)", sel, "pair_selection.csv")
    with c2:
        csv_button("Download trade log (CSV)", period.pairs.trades, f"pairs_trades_{period.name}.csv")
    with c3:
        csv_button("Download daily results (CSV)", period.pairs.daily, f"pairs_daily_{period.name}.csv")

# ---------------------------------------------------------------------------
# Tab 2: Momentum vs benchmark
# ---------------------------------------------------------------------------

with tab_mom:
    bench = data_cfg.benchmark
    st.caption(f"Momentum: 1/N sleeves over {', '.join(data_cfg.momentum_universe)}; each sleeve holds its stock "
               f"when the 60-day return is positive, else cash. Benchmark: {bench} buy-and-hold with the same "
               "execution and cost assumptions.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(line_chart({"Momentum": period.momentum.daily["value"], f"{bench} buy-and-hold": period.spy.daily["value"]},
                                   [BLUE, ORANGE], f"Portfolio value ($), {period_label}", "value ($)"),
                        use_container_width=True)
    with right:
        st.plotly_chart(line_chart({"Momentum": period.momentum.daily["drawdown"], f"{bench} buy-and-hold": period.spy.daily["drawdown"]},
                                   [BLUE, ORANGE], f"Drawdown, {period_label}", "drawdown", percent=True),
                        use_container_width=True)
    st.subheader("Metrics")
    st.caption("Only the out-of-sample columns are a genuine test. The momentum universe was chosen with "
               "hindsight (selection bias), so even out-of-sample momentum results are optimistic.")
    show_metrics(momentum_metrics_table(res, bench, rf))
    c1, c2 = st.columns(2)
    with c1:
        csv_button("Download momentum daily (CSV)", period.momentum.daily, f"momentum_daily_{period.name}.csv")
    with c2:
        csv_button(f"Download {bench} daily (CSV)", period.spy.daily, f"benchmark_daily_{period.name}.csv")

# ---------------------------------------------------------------------------
# Tab 3: Methodology
# ---------------------------------------------------------------------------

with tab_method:
    st.markdown(r"""
### Execution convention
* Signals use information up to the **close of day t**.
* Trades execute at the **adjusted open of day t+1**.
* Positions are marked to market at each day's close.
* The strategy earns nothing before its trade executes; the overnight move from close t to open t+1 is not captured.

### Pairs trading
* **Hedge ratio** (OLS on training prices): $A_t = \alpha + \beta B_t + \varepsilon_t$
* **Spread** (training $\alpha, \beta$ used everywhere): $S_t = A_t - \alpha - \beta B_t$
* **Z-score** (trailing window $w$, includes day $t$): $z_t = \dfrac{S_t - \text{mean}_w(S)_t}{\text{std}_w(S)_t}$
* **Engle–Granger test**: OLS of A on B, then a unit-root test on the residuals, with MacKinnon critical values.
  H0 = no cointegration. A pair passes if p < 0.05. The test is asymmetric; we always regress A on B.
* **Half-life**: regress $\Delta S_t$ on $S_{t-1}$: $\Delta S_t = c + \lambda S_{t-1}$, half-life $= -\ln 2 / \lambda$ (NaN if $\lambda \ge 0$).
* **Rules**: flat and $z < -2$ → long spread (long A, short β·B); flat and $z > 2$ → short spread;
  exit at $z$ crossing 0; stop-loss if $|z| > 4$ against the position, then no re-entry until $|z| < 2$.
  No entry when $|z| > 4$; no same-day flip.
* **Selection rule (fixed in advance)**: trade every pair with p < 0.05; if fewer than 2 pass, add the next best,
  labelled "failed cointegration threshold: exploratory". Pairs with β ≤ 0 are not traded.
* **Sizing**: $n \cdot open_A + \beta n \cdot open_B = \text{gross exposure} \times \text{equity}$; share counts fixed until exit.

### Momentum
* Signal per stock: hold if $P_t / P_{t-60} - 1 > 0$, else cash. Equal 1/N sleeves; cash is not redistributed.

### Costs and accounting
* Transaction cost: 10 bp × |shares traded| × execution price, on **every leg**.
* Borrow fee: 0.50%/252 per day on the value of short shares at the close.
* Cash and short-sale proceeds earn 0%. No margin calls are modelled.

### Metrics
* Sharpe $= \dfrac{\text{mean}(r - r_f)}{\text{std}(r - r_f)}\sqrt{252}$; Sortino uses downside deviation $\sqrt{\text{mean}(\min(r-r_f,0)^2)}$.
* Max drawdown = worst fall from a running peak. Calmar = CAGR / |max drawdown|.
* Beta and alpha: OLS of daily excess returns on the benchmark's excess returns; annualized alpha = daily × 252.
* $r_f$ daily $= (1 + r_f^{annual})^{1/252} - 1$.

### Limitations
* **Selection bias**: the candidate pairs and the momentum stocks were chosen with hindsight. **Survivorship bias**: today's large companies.
* **Multiple testing**: 5 pairs tested at 5%.
* **Regime change**: cointegration estimated on 2015–2022 can break (see KO/PEP out-of-sample).
* Hedge-ratio neutral ≠ dollar neutral ≠ beta neutral.
* No slippage beyond the fixed cost, no short-availability limits, no margin, fractional shares.
* Yahoo adjusted data can be revised; dividends are treated as reinvested in the adjusted prices.
* Past results do not predict future performance.
""")
