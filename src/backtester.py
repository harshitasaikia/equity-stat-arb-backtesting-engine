"""Share-based long/short backtesting engine with transaction and borrow costs.

Execution convention
--------------------
    * A strategy decides its target at the CLOSE of day t (using data up to
      and including that close).
    * The trade executes at the (adjusted) OPEN of day t+1.
    * Positions are marked to market at each day's CLOSE.
So a strategy earns nothing from before its trade executes. The overnight
move from close t to open t+1 is NOT captured. A target decided on the last
day of the data never executes.

Accounting (all in dollars)
---------------------------
    cash changes only through trades, transaction costs and borrow fees
    (cash earns 0% interest; short-sale proceeds are credited to cash and
    also earn nothing).

    value_t = cash_t + sum_i shares_i * close_{i,t}

    transaction cost = cost_rate * |shares traded| * execution price,
                       charged on EVERY leg of every trade
    borrow fee (each day, on shares short at the close)
                     = daily_borrow_rate * |short shares| * close
                       (daily_borrow_rate = 0.5% / 252 by default)

    A position is charged borrow for every close at which it is held,
    including the entry day; on the exit day the shares are gone by the close.

Sizing
------
    Pairs: at entry, choose n with
        n * open_A + beta * n * open_B = gross_exposure * equity
    where equity = the sub-account's value at the previous close. Long spread
    = +n shares A and -beta*n shares B (signs flipped for short spread). The
    share counts then stay FIXED until exit, so the dollar weights drift as
    prices move. Fractional shares are allowed (a simplification).
    Sleeves (momentum / buy-and-hold): when the signal turns on, buy as many
    shares as the sleeve's cash covers including the cost; when it turns
    off, sell everything.

Not modelled (documented limitations): margin requirements and margin calls,
interest on cash or short proceeds, slippage beyond the fixed cost, share
availability for shorting, whole-share rounding.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config.settings import BacktestConfig

logger = logging.getLogger(__name__)

# Daily columns that are plain dollar amounts and can be summed across sub-accounts.
ADDITIVE_COLUMNS = [
    "cash", "value", "gross_exposure", "net_exposure", "turnover",
    "transaction_costs", "borrow_costs", "gross_pnl", "net_pnl",
]
DAILY_COLUMNS = ADDITIVE_COLUMNS + ["returns", "drawdown"]

_SHARE_TOL = 1e-12  # share changes smaller than this are treated as "no trade"

# A sizing function: (decision at previous close, today's open prices,
# current shares, equity at previous close, current cash) -> target shares.
SizeFn = Callable[[object, np.ndarray, np.ndarray, float, float], np.ndarray]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """Everything a backtest produces.

    daily: one row per date with columns
        cash, value, gross_exposure (sum |shares*close|),
        net_exposure (sum shares*close), turnover (traded notional, $),
        transaction_costs, borrow_costs,
        gross_pnl (P&L before costs), net_pnl (change in value),
        returns (value_t / value_{t-1} - 1), drawdown (value / running peak - 1)
    positions: shares held at each close, one column per asset.
    trades: one row per round trip (see _build_trades for columns).
    initial_capital: starting cash.
    label: name used in logs and tables.
    skipped_pairs: pairs that were NOT traded because their hedge ratio
        beta was <= 0, as {"pair": "A/B", "beta": value}. Reported in outputs.
    """

    daily: pd.DataFrame
    positions: pd.DataFrame
    trades: pd.DataFrame
    initial_capital: float
    label: str = ""
    skipped_pairs: list[dict] = field(default_factory=list)

    @property
    def value(self) -> pd.Series:
        return self.daily["value"]

    @property
    def returns(self) -> pd.Series:
        return self.daily["returns"]


@dataclass
class _Execution:
    """One executed rebalance (internal record used to build the trade log)."""

    day_index: int
    shares_before: np.ndarray
    shares_after: np.ndarray
    prices: np.ndarray
    cost: float
    cash_before: float
    cash_after: float


@dataclass
class PairInput:
    """What the portfolio backtest needs for one selected pair."""

    ticker_a: str
    ticker_b: str
    beta: float
    position: pd.Series                 # +1 / 0 / -1 target per date
    events: pd.DataFrame | None = None  # from the pairs state machine (for z / reasons)

    @property
    def name(self) -> str:
        return f"{self.ticker_a}/{self.ticker_b}"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_prices(open_px: pd.DataFrame, close_px: pd.DataFrame) -> None:
    for name, df in (("open_px", open_px), ("close_px", close_px)):
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError(f"{name} must be a non-empty DataFrame.")
        if df.isna().any().any():
            raise ValueError(f"{name} contains NaN prices.")
        if (df <= 0).any().any():
            raise ValueError(f"{name} contains non-positive prices.")
    if not open_px.index.equals(close_px.index) or list(open_px.columns) != list(close_px.columns):
        raise ValueError("open_px and close_px must have identical dates and columns.")
    if not close_px.index.is_monotonic_increasing or close_px.index.has_duplicates:
        raise ValueError("Price dates must be unique and sorted ascending.")


def _validate_decisions(decisions: pd.Series, index: pd.Index, allowed: set[int], name: str) -> None:
    if not isinstance(decisions, pd.Series):
        raise TypeError(f"{name} must be a pandas Series.")
    if not decisions.index.equals(index):
        raise ValueError(f"{name} must have exactly the same dates as the prices.")
    if decisions.isna().any() or not decisions.isin(list(allowed)).all():
        raise ValueError(f"{name} must contain only {sorted(allowed)}.")


def _check_capital(initial_capital: float) -> None:
    if not initial_capital > 0:
        raise ValueError(f"initial_capital must be > 0, got {initial_capital}.")


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------

def _simulate(
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    decisions: pd.Series,
    size_fn: SizeFn,
    initial_capital: float,
    config: BacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, list[_Execution]]:
    """Day-by-day accounting loop shared by every strategy.

    For each day i:
        1. OPEN:  ask size_fn for target shares, using the decision made at
                  the previous close (decisions[i-1]); trade the difference at
                  open prices; pay transaction costs.
        2. CLOSE: pay the borrow fee on short positions; mark to market.
    """
    dates = close_px.index
    opens = open_px.to_numpy(dtype=float)
    closes = close_px.to_numpy(dtype=float)
    dec = decisions.to_numpy()
    n_days, n_assets = closes.shape

    shares = np.zeros(n_assets)
    cash = float(initial_capital)
    prev_value = float(initial_capital)

    rows = np.zeros((n_days, len(ADDITIVE_COLUMNS)))
    positions = np.zeros((n_days, n_assets))
    executions: list[_Execution] = []

    for i in range(n_days):
        # ---- 1. open: execute yesterday's decision --------------------------
        traded_notional = 0.0
        cost = 0.0
        if i > 0:
            target = np.asarray(size_fn(dec[i - 1], opens[i], shares.copy(), prev_value, cash), dtype=float)
            trade = target - shares
            if np.any(np.abs(trade) > _SHARE_TOL):
                traded_notional = float(np.sum(np.abs(trade) * opens[i]))
                cost = config.transaction_cost_rate * traded_notional
                cash_before = cash
                # Buying (trade > 0) spends cash; selling/shorting (trade < 0) adds cash.
                cash -= float(np.dot(trade, opens[i])) + cost
                executions.append(
                    _Execution(i, shares.copy(), target.copy(), opens[i].copy(), cost, cash_before, cash)
                )
                shares = target

        # ---- 2. close: borrow fee, then mark to market ----------------------
        short_notional = float(np.sum(-np.minimum(shares, 0.0) * closes[i]))
        borrow = config.daily_borrow_rate * short_notional
        cash -= borrow

        holdings = shares * closes[i]
        value = cash + float(holdings.sum())
        net_pnl = value - prev_value
        rows[i] = [
            cash,
            value,
            float(np.abs(holdings).sum()),   # gross exposure
            float(holdings.sum()),           # net exposure
            traded_notional,                 # turnover ($)
            cost,
            borrow,
            net_pnl + cost + borrow,         # gross P&L (before costs)
            net_pnl,
        ]
        positions[i] = shares
        prev_value = value

    daily = pd.DataFrame(rows, index=dates, columns=ADDITIVE_COLUMNS)
    _add_returns_and_drawdown(daily, initial_capital)
    positions_df = pd.DataFrame(positions, index=dates, columns=close_px.columns)
    return daily, positions_df, executions


def _add_returns_and_drawdown(daily: pd.DataFrame, initial_capital: float) -> None:
    """Add 'returns' and 'drawdown' columns in place.

    Formulas:
        returns_t  = value_t / value_{t-1} - 1        (value_{-1} = initial capital)
        drawdown_t = value_t / max(initial, value_0..value_t) - 1     (<= 0)
    """
    value = daily["value"]
    previous = value.shift(1)
    previous.iloc[0] = initial_capital
    daily["returns"] = value / previous - 1.0
    peak = np.maximum.accumulate(np.r_[initial_capital, value.to_numpy()])[1:]
    daily["drawdown"] = value.to_numpy() / peak - 1.0


# ---------------------------------------------------------------------------
# Trade log
# ---------------------------------------------------------------------------

def _lookup_event(events: pd.DataFrame | None, date: pd.Timestamp, entry: bool) -> tuple[float, str | None]:
    """Find the z-score and reason recorded by the state machine on a signal date."""
    if events is None or events.empty:
        return float("nan"), None
    rows = events[events["date"] == date]
    rows = rows[(rows["reason"] == "entry") if entry else (rows["reason"] != "entry")]
    if rows.empty:
        return float("nan"), None
    return float(rows["zscore"].iloc[0]), str(rows["reason"].iloc[0])


def _build_trades(
    executions: list[_Execution],
    daily: pd.DataFrame,
    assets: Sequence[str],
    events: pd.DataFrame | None,
    book: str,
) -> pd.DataFrame:
    """Turn executions into round trips (flat -> position -> flat).

    Columns: book, direction (+1 long / -1 short; for pairs, long spread =
    long A), entry_signal_date (close where the decision was made),
    entry_date (open where it executed), entry_z, exit_signal_date,
    exit_date, exit_z, reason, asset_a/asset_b, shares_a/shares_b,
    entry_price_*, exit_price_*, transaction_costs, borrow_costs, pnl, status.

    Trade P&L is exact: all money flows go through cash, so
        P&L = cash after the exit trade - cash before the entry trade
    which includes both legs' entry and exit costs and all borrow fees.
    A trade still open on the last day is marked to market:
        P&L = final value - cash before the entry trade     (status "open")
    """
    dates = daily.index
    legs = ["a", "b"][: len(assets)]   # generic leg names so logs of different books stack cleanly
    records: list[dict] = []
    current: dict | None = None

    for ex in executions:
        was_flat = not np.any(np.abs(ex.shares_before) > _SHARE_TOL)
        now_flat = not np.any(np.abs(ex.shares_after) > _SHARE_TOL)
        signal_date = dates[ex.day_index - 1]
        if was_flat and not now_flat:
            entry_z, _ = _lookup_event(events, signal_date, entry=True)
            current = {
                "book": book,
                "direction": int(np.sign(ex.shares_after[0])),
                "entry_signal_date": signal_date,
                "entry_date": dates[ex.day_index],
                "entry_z": entry_z,
                **{f"asset_{k}": a for k, a in zip(legs, assets)},
                **{f"shares_{k}": s for k, s in zip(legs, ex.shares_after)},
                **{f"entry_price_{k}": p for k, p in zip(legs, ex.prices)},
                "_entry_index": ex.day_index,
                "_cash_before": ex.cash_before,
                "_entry_cost": ex.cost,
            }
        elif not was_flat and now_flat and current is not None:
            exit_z, reason = _lookup_event(events, signal_date, entry=False)
            borrow = float(daily["borrow_costs"].iloc[current["_entry_index"]: ex.day_index + 1].sum())
            current.update({
                "exit_signal_date": signal_date,
                "exit_date": dates[ex.day_index],
                "exit_z": exit_z,
                "reason": reason or "signal",
                **{f"exit_price_{k}": p for k, p in zip(legs, ex.prices)},
                "transaction_costs": current["_entry_cost"] + ex.cost,
                "borrow_costs": borrow,
                "pnl": ex.cash_after - current["_cash_before"],
                "status": "closed",
            })
            records.append(current)
            current = None

    if current is not None:  # still open at the end of the data
        borrow = float(daily["borrow_costs"].iloc[current["_entry_index"]:].sum())
        current.update({
            "exit_signal_date": pd.NaT, "exit_date": pd.NaT, "exit_z": float("nan"),
            "reason": "open_at_end",
            **{f"exit_price_{k}": float("nan") for k in legs},
            "transaction_costs": current["_entry_cost"],
            "borrow_costs": borrow,
            "pnl": float(daily["value"].iloc[-1]) - current["_cash_before"],
            "status": "open",
        })
        records.append(current)

    columns = (
        ["book", "direction", "entry_signal_date", "entry_date", "entry_z",
         "exit_signal_date", "exit_date", "exit_z", "reason"]
        + [f"asset_{k}" for k in legs]
        + [f"shares_{k}" for k in legs]
        + [f"entry_price_{k}" for k in legs]
        + [f"exit_price_{k}" for k in legs]
        + ["transaction_costs", "borrow_costs", "pnl", "status"]
    )
    return pd.DataFrame(records).reindex(columns=columns) if records else pd.DataFrame(columns=columns)


# ---------------------------------------------------------------------------
# Public backtests
# ---------------------------------------------------------------------------

def backtest_pair(
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    position: pd.Series,
    beta: float,
    initial_capital: float,
    config: BacktestConfig | None = None,
    gross_exposure: float = 1.0,
    events: pd.DataFrame | None = None,
    label: str = "",
) -> BacktestResult:
    """Backtest one pair from its +1/0/-1 target position series.

    Args:
        open_px, close_px: two columns each, [A, B], same dates.
        position: target spread position decided at each close (+1/0/-1).
            Must not jump directly between +1 and -1 (go through 0).
        beta: training hedge ratio; must be > 0.
        initial_capital: capital allocated to this pair.
        config: costs; defaults to BacktestConfig().
        gross_exposure: gross notional at entry as a multiple of equity.
        events: state-machine events, used only to fill z / reason in the trade log.

    Raises:
        ValueError: beta <= 0, invalid prices or positions.
    """
    config = config or BacktestConfig()
    _check_capital(initial_capital)
    _validate_prices(open_px, close_px)
    if open_px.shape[1] != 2:
        raise ValueError("A pair backtest needs exactly two price columns [A, B].")
    if not beta > 0:
        raise ValueError(f"beta must be > 0 for a pair trade, got {beta}.")
    if gross_exposure <= 0:
        raise ValueError(f"gross_exposure must be > 0, got {gross_exposure}.")
    _validate_decisions(position, close_px.index, {-1, 0, 1}, "position")
    if (position.diff().abs() > 1).any():
        raise ValueError("position jumps directly between +1 and -1; it must pass through 0.")

    label = label or "/".join(map(str, close_px.columns))

    def size_pair(decision, open_row, shares, equity, cash):
        target_state = int(decision)
        current_state = int(np.sign(shares[0]))
        if target_state == current_state:
            return shares                        # hold: share counts stay fixed
        if target_state == 0:
            return np.zeros(2)                   # exit both legs
        if equity <= 0:
            logger.warning("%s: equity %.2f <= 0, entry skipped.", label, equity)
            return shares
        # n * open_A + beta * n * open_B = gross_exposure * equity
        n = gross_exposure * equity / (open_row[0] + beta * open_row[1])
        return np.array([target_state * n, -target_state * beta * n])

    daily, positions, executions = _simulate(open_px, close_px, position, size_pair, initial_capital, config)
    trades = _build_trades(executions, daily, list(close_px.columns), events, label)
    return BacktestResult(daily, positions, trades, float(initial_capital), label)


def backtest_pairs_portfolio(
    pairs: Sequence[PairInput],
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    initial_capital: float,
    config: BacktestConfig | None = None,
    gross_exposure: float = 1.0,
) -> BacktestResult:
    """Backtest several pairs, splitting capital equally among the tradable ones.

    Pairs with beta <= 0 are skipped with a warning (a negative hedge ratio
    does not make sense for these pairs) and get no capital.

    Raises:
        ValueError: no pairs given, or none with beta > 0.
    """
    if not pairs:
        raise ValueError("No pairs to backtest.")
    tradable = []
    skipped = []
    for p in pairs:
        if p.beta > 0:
            tradable.append(p)
        else:
            logger.warning("%s: hedge ratio beta = %.4f <= 0; skipping this pair.", p.name, p.beta)
            skipped.append({"pair": p.name, "beta": float(p.beta)})
    if not tradable:
        raise ValueError("No pair has a positive hedge ratio; nothing to backtest.")

    capital_each = initial_capital / len(tradable)
    results = []
    for p in tradable:
        cols = [p.ticker_a, p.ticker_b]
        results.append(
            backtest_pair(
                open_px[cols], close_px[cols], p.position, p.beta, capital_each,
                config, gross_exposure, p.events, label=p.name,
            )
        )
    combined = combine_results(results, label="pairs portfolio")
    combined.skipped_pairs = skipped
    return combined


def backtest_sleeves(
    open_px: pd.DataFrame,
    close_px: pd.DataFrame,
    signals: pd.DataFrame,
    initial_capital: float,
    config: BacktestConfig | None = None,
    label: str = "",
) -> BacktestResult:
    """Long-only sleeve backtest (momentum, buy-and-hold).

    Capital is split into N equal sleeves, one per asset. Each sleeve is
    either fully invested in its asset (signal 1) or in cash (signal 0).
    A signal change at the close of t is traded at the open of t+1.

    Args:
        signals: 0/1 per asset and date (same dates and columns as prices).
    """
    config = config or BacktestConfig()
    _check_capital(initial_capital)
    _validate_prices(open_px, close_px)
    if not isinstance(signals, pd.DataFrame) or list(signals.columns) != list(close_px.columns):
        raise ValueError("signals must be a DataFrame with the same columns as the prices.")

    cost_rate = config.transaction_cost_rate

    def size_sleeve(decision, open_row, shares, equity, cash):
        if int(decision) == 1 and shares[0] == 0:
            if cash <= 0:
                return shares
            # spend all cash including the cost: n * open * (1 + cost_rate) = cash
            return np.array([cash / (open_row[0] * (1.0 + cost_rate))])
        if int(decision) == 0 and shares[0] != 0:
            return np.zeros(1)
        return shares

    capital_each = initial_capital / close_px.shape[1]
    results = []
    for asset in close_px.columns:
        _validate_decisions(signals[asset], close_px.index, {0, 1}, f"signals[{asset}]")
        daily, positions, executions = _simulate(
            open_px[[asset]], close_px[[asset]], signals[asset], size_sleeve, capital_each, config
        )
        trades = _build_trades(executions, daily, [asset], None, str(asset))
        results.append(BacktestResult(daily, positions, trades, capital_each, str(asset)))
    return combine_results(results, label=label or "sleeves")


def combine_results(results: Sequence[BacktestResult], label: str = "portfolio") -> BacktestResult:
    """Add up sub-account results that share the same dates.

    Dollar columns are summed; returns and drawdown are recomputed from the
    combined value. Position columns are prefixed with the sub-account label
    (e.g. "KO/PEP:KO"); trade logs are stacked.
    """
    if not results:
        raise ValueError("No results to combine.")
    index = results[0].daily.index
    if any(not r.daily.index.equals(index) for r in results):
        raise ValueError("All results must cover the same dates.")

    total_capital = sum(r.initial_capital for r in results)
    daily = sum(r.daily[ADDITIVE_COLUMNS] for r in results)
    daily = daily.copy()
    _add_returns_and_drawdown(daily, total_capital)

    positions = pd.concat(
        [r.positions.add_prefix(f"{r.label}:") for r in results], axis=1
    )
    trade_frames = [r.trades for r in results if not r.trades.empty]
    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else results[0].trades.iloc[0:0]
    return BacktestResult(daily, positions, trades, total_capital, label)
