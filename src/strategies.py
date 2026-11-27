"""Trading strategies: pairs (flagship), time-series momentum, buy-and-hold.

Common interface
----------------
Each strategy turns data known at the CLOSE of day t into a TARGET POSITION
for day t, indexed by date:
    * pairs:     +1 (long spread), -1 (short spread) or 0 (flat)
    * momentum:  target portfolio weight per asset (0 or 1/N)
    * buy-and-hold: target weight 1/N per asset (1.0 for a single asset)
Strategies never trade. The backtester (step 6) executes a change in target
at the OPEN of day t+1, so no strategy profits from information it uses.

Pairs state machine (written as an explicit loop on purpose)
------------------------------------------------------------
States: +1 = long spread (long A, short B), -1 = short spread, 0 = flat.

    FLAT (not blocked):
        entry_z < |z| <= stop_z and z < 0    -> LONG  (+1)   event "entry"
        entry_z < |z| <= stop_z and z > 0    -> SHORT (-1)   event "entry"
    LONG (+1):
        z >= -exit_z                         -> FLAT  event "exit_mean_reversion"
        z < -stop_z                          -> FLAT  event "exit_stop", then BLOCKED
    SHORT (-1):
        z <= +exit_z                         -> FLAT  event "exit_mean_reversion"
        z > +stop_z                          -> FLAT  event "exit_stop", then BLOCKED
    FLAT and BLOCKED (after a stop):
        stay flat until |z| < entry_z, then unblock (entries allowed from the
        NEXT day on).

Design choices (documented because the spec leaves them open):
    * No entry when |z| > stop_z. Entering would immediately break the stop rule.
    * An exit always goes to FLAT; there is no same-day flip from long to
      short. A new entry can happen the next day.
    * Stops are directional: a stop is a move AGAINST the position. A long
      position whose z overshoots to, say, +4.5 has moved in its favour and
      exits as "exit_mean_reversion".
    * z = NaN (warm-up, zero rolling std): no new entry; an open position is
      held, because without a valid z neither exit rule can be evaluated.
    * A position still open on the last day has no exit event. The
      backtester decides what to do with it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config.settings import MomentumConfig, PairsConfig
from src.cointegration import compute_spread
from src.indicators import rolling_zscore, trailing_return

logger = logging.getLogger(__name__)

LONG_SPREAD, FLAT, SHORT_SPREAD = 1, 0, -1

EVENT_ENTRY = "entry"
EVENT_EXIT_MEAN_REVERSION = "exit_mean_reversion"
EVENT_EXIT_STOP = "exit_stop"

EVENT_COLUMNS = ["date", "reason", "direction", "zscore"]


# ---------------------------------------------------------------------------
# Pairs trading
# ---------------------------------------------------------------------------

@dataclass
class PairsSignalResult:
    """Output of the pairs state machine.

    position: target spread position per date (+1 / 0 / -1, integers).
    events: one row per entry/exit with columns
        date, reason ("entry" / "exit_mean_reversion" / "exit_stop"),
        direction (+1 long spread / -1 short spread; for exits, the position
        being closed), zscore (z on that date).
    """

    position: pd.Series
    events: pd.DataFrame


@dataclass
class PairsStrategyResult:
    """Spread, z-score and signals for one pair."""

    spread: pd.Series
    zscore: pd.Series
    position: pd.Series
    events: pd.DataFrame


def generate_pairs_signals(zscore: pd.Series, config: PairsConfig | None = None) -> PairsSignalResult:
    """Run the pairs state machine over a z-score series (see module docstring).

    Args:
        zscore: z_t for each date (NaN allowed, e.g. during warm-up).
        config: thresholds (entry_z, exit_z, stop_z). PairsConfig validates
            that stop_z > entry_z > exit_z >= 0.

    Returns:
        PairsSignalResult with the position series and the event log.

    Raises:
        TypeError: zscore is not a pandas Series.
        ValueError: zscore is empty or not numeric.
    """
    config = config or PairsConfig()
    if not isinstance(zscore, pd.Series):
        raise TypeError(f"zscore must be a pandas Series, got {type(zscore).__name__}.")
    if zscore.empty:
        raise ValueError("zscore is empty.")
    if not pd.api.types.is_numeric_dtype(zscore):
        raise ValueError("zscore must be numeric.")

    entry, exit_, stop = config.entry_z, config.exit_z, config.stop_z

    state = FLAT
    blocked = False            # True after a stop-loss, until |z| < entry
    positions = np.zeros(len(zscore), dtype=int)
    events: list[dict] = []

    for i, (date, z) in enumerate(zscore.items()):
        z_valid = not math.isnan(z)

        if state == LONG_SPREAD and z_valid:
            if z >= -exit_:
                events.append({"date": date, "reason": EVENT_EXIT_MEAN_REVERSION, "direction": LONG_SPREAD, "zscore": z})
                state = FLAT
            elif z < -stop:
                events.append({"date": date, "reason": EVENT_EXIT_STOP, "direction": LONG_SPREAD, "zscore": z})
                state = FLAT
                blocked = True

        elif state == SHORT_SPREAD and z_valid:
            if z <= exit_:
                events.append({"date": date, "reason": EVENT_EXIT_MEAN_REVERSION, "direction": SHORT_SPREAD, "zscore": z})
                state = FLAT
            elif z > stop:
                events.append({"date": date, "reason": EVENT_EXIT_STOP, "direction": SHORT_SPREAD, "zscore": z})
                state = FLAT
                blocked = True

        elif state == FLAT and z_valid:
            # This branch is skipped on a day when we just exited (state was
            # not FLAT when the if/elif chain started), so no same-day re-entry.
            if blocked:
                if abs(z) < entry:
                    blocked = False   # entries allowed again from the next day
            elif entry < abs(z) <= stop:
                state = LONG_SPREAD if z < 0 else SHORT_SPREAD
                events.append({"date": date, "reason": EVENT_ENTRY, "direction": state, "zscore": z})

        positions[i] = state

    position = pd.Series(positions, index=zscore.index, name="position")
    events_df = pd.DataFrame(events, columns=EVENT_COLUMNS)
    logger.debug("Pairs signals: %d event(s), final state %d.", len(events_df), state)
    return PairsSignalResult(position=position, events=events_df)


def run_pairs_strategy(
    price_a: pd.Series,
    price_b: pd.Series,
    alpha: float,
    beta: float,
    config: PairsConfig | None = None,
    signal_start: str | pd.Timestamp | None = None,
) -> PairsStrategyResult:
    """Spread -> rolling z-score -> state machine, for one pair.

    Formulas:
        S_t = A_t - alpha - beta * B_t                       (alpha, beta from TRAINING)
        z_t = (S_t - mean_w(S)_t) / std_w(S)_t               (trailing window w, includes t)

    Pass prices that start at least ``window`` days before the period you
    want to trade (e.g. include the end of the training period), so the
    z-score is warmed up by the first test day. That only uses PAST data.

    signal_start: if given, the spread and z-score are computed on ALL the
    prices passed in (so earlier days warm up the rolling window), but the
    state machine starts FLAT on ``signal_start``, and every returned series
    begins there. This stops a backtest window from inheriting a position
    opened before the window began.
    """
    config = config or PairsConfig()
    spread = compute_spread(price_a, price_b, alpha, beta)
    z = rolling_zscore(spread, config.zscore_window).rename("zscore")
    if signal_start is not None:
        spread = spread.loc[pd.Timestamp(signal_start):]
        z = z.loc[pd.Timestamp(signal_start):]
        if z.empty:
            raise ValueError(f"No data on or after signal_start={signal_start}.")
    signals = generate_pairs_signals(z, config)
    return PairsStrategyResult(spread=spread, zscore=z, position=signals.position, events=signals.events)


# ---------------------------------------------------------------------------
# Momentum and buy-and-hold
# ---------------------------------------------------------------------------

def momentum_signals(prices: pd.DataFrame, config: MomentumConfig | None = None) -> pd.DataFrame:
    """Time-series momentum signal per asset: 1 = hold, 0 = cash.

    Formula:
        signal_{i,t} = 1  if  P_{i,t} / P_{i,t-L} - 1 > 0,   else 0

    During the first L days (not enough history) the signal is 0 (stay in
    cash). A return of exactly 0 gives 0.
    """
    config = config or MomentumConfig()
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a DataFrame with one column per asset.")
    trailing = trailing_return(prices, config.lookback)
    # NaN > 0 is False, so warm-up rows become 0 automatically.
    return (trailing > 0).astype(int)


def momentum_target_weights(signals: pd.DataFrame) -> pd.DataFrame:
    """Equal 1/N sleeves: each asset gets weight 1/N when its signal is 1, else 0.

    Formula:
        w_{i,t} = signal_{i,t} / N

    A sleeve whose signal is 0 sits in cash. Its capital is NOT moved to
    the other assets, so total invested weight is between 0 and 1. Long-only.
    """
    if not isinstance(signals, pd.DataFrame) or signals.empty:
        raise ValueError("signals must be a non-empty DataFrame.")
    if not signals.isin([0, 1]).all().all():
        raise ValueError("signals must contain only 0 and 1.")
    return signals.astype(float) / signals.shape[1]


def buy_and_hold_weights(prices: pd.DataFrame) -> pd.DataFrame:
    """Target weight 1/N in every asset on every date (1.0 for a single asset).

    Like every strategy, the backtester buys at the next day's open, so the
    benchmark follows exactly the same execution assumptions as momentum.
    """
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame.")
    n = prices.shape[1]
    return pd.DataFrame(1.0 / n, index=prices.index, columns=prices.columns)
