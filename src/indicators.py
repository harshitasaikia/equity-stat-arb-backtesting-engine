"""Basic time-series indicators: returns, rolling statistics, z-score, momentum.

Every function works on a pandas Series (one asset) or a DataFrame (one
column per asset, computed column by column) and returns the same shape with
the same index.

No look-ahead
-------------
Every value at date t uses data from t and earlier only:
    * returns compare t with t-1 (or t-lookback) via ``shift``, which moves
      values DOWN (later in time), so row t sees row t-1's value.
    * rolling windows are "trailing": the window for row t covers rows
      t-window+1 ... t.
Changing a value after t therefore never changes an output at or before t,
and the tests check this.

Warm-up NaNs
------------
At the start of a series there is not enough history (no previous price
for a return, fewer than ``window`` points for a rolling statistic). Those
outputs are NaN ("not available"), never a made-up number.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SeriesOrFrame = pd.Series | pd.DataFrame

# A rolling std below this (relative to the size of the numbers involved)
# is treated as exactly zero. Floating-point arithmetic can turn a true zero
# into something like 1e-15, which would make a z-score explode.
_ZERO_STD_RELATIVE_TOL = 1e-10


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _check_data(data: SeriesOrFrame, name: str = "data") -> None:
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        raise TypeError(f"{name} must be a pandas Series or DataFrame, got {type(data).__name__}.")
    if data.empty:
        raise ValueError(f"{name} is empty.")


def _check_prices(prices: SeriesOrFrame) -> None:
    """Prices for return calculations must be present and strictly positive."""
    _check_data(prices, "prices")
    if prices.isna().to_numpy().any():
        raise ValueError("prices contain NaN; clean the data first (prices are never filled in).")
    if (prices <= 0).to_numpy().any():
        raise ValueError("prices must be strictly positive to compute returns.")


def _check_window(window: int, minimum: int, name: str = "window") -> None:
    # bool is a subclass of int in Python, so exclude it explicitly.
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {window!r}.")
    if window < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {window}.")


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def simple_returns(prices: SeriesOrFrame) -> SeriesOrFrame:
    """Daily simple (percentage) returns.

    Formula:
        r_t = P_t / P_{t-1} - 1

    Example: 100 -> 102 gives r = 0.02 (+2%). The first row is NaN.

    Raises:
        ValueError: empty input, NaN or non-positive prices.
    """
    _check_prices(prices)
    return prices / prices.shift(1) - 1.0


def log_returns(prices: SeriesOrFrame) -> SeriesOrFrame:
    """Daily log (continuously compounded) returns.

    Formula:
        l_t = ln(P_t / P_{t-1}) = ln(1 + r_t)

    Log returns add up over time: l_1 + l_2 = ln(P_2 / P_0). The first row is NaN.

    Raises:
        ValueError: empty input, NaN or non-positive prices.
    """
    _check_prices(prices)
    return np.log(prices / prices.shift(1))


def trailing_return(prices: SeriesOrFrame, lookback: int) -> SeriesOrFrame:
    """Total return over the past ``lookback`` rows (the momentum indicator).

    Formula:
        R_t = P_t / P_{t-lookback} - 1

    The first ``lookback`` rows are NaN.

    Raises:
        ValueError: lookback < 1, empty input, NaN or non-positive prices.
    """
    _check_window(lookback, 1, "lookback")
    _check_prices(prices)
    return prices / prices.shift(lookback) - 1.0


def normalize_to_base(prices: SeriesOrFrame, base: float = 100.0) -> SeriesOrFrame:
    """Rescale prices so every series starts at ``base`` (for comparing on one chart).

    Formula:
        N_t = base * P_t / P_0

    Raises:
        ValueError: empty input, NaN or non-positive prices.
    """
    _check_prices(prices)
    return prices / prices.iloc[0] * base


# ---------------------------------------------------------------------------
# Rolling statistics
# ---------------------------------------------------------------------------

def rolling_mean(data: SeriesOrFrame, window: int) -> SeriesOrFrame:
    """Trailing moving average.

    Formula:
        mean_t = (1/w) * sum_{k=0..w-1} x_{t-k}

    The first ``window - 1`` rows are NaN (``min_periods=window``). Works on
    any numbers, including negative ones (e.g. a spread).

    Raises:
        ValueError: window < 1 or empty input.
    """
    _check_window(window, 1)
    _check_data(data)
    return data.rolling(window=window, min_periods=window).mean()


def rolling_std(data: SeriesOrFrame, window: int) -> SeriesOrFrame:
    """Trailing sample standard deviation.

    Formula (sample std, dividing by w - 1):
        std_t = sqrt( sum_{k=0..w-1} (x_{t-k} - mean_t)^2 / (w - 1) )

    The first ``window - 1`` rows are NaN.

    Raises:
        ValueError: window < 2 (a sample std needs at least 2 points) or empty input.
    """
    _check_window(window, 2)
    _check_data(data)
    return data.rolling(window=window, min_periods=window).std(ddof=1)


def rolling_zscore(data: SeriesOrFrame, window: int) -> SeriesOrFrame:
    """Trailing z-score: how many standard deviations x_t is from its recent mean.

    Formula:
        z_t = (x_t - mean_w(x)_t) / std_w(x)_t

    where mean and std use the trailing window ending at (and including) t.

    Edge cases:
        * first ``window - 1`` rows: NaN (warm-up)
        * std == 0 (all values in the window equal): NaN, not +/-inf
        * any NaN inside the window: NaN

    Raises:
        ValueError: window < 2 or empty input.
    """
    _check_window(window, 2)
    _check_data(data)
    mean = rolling_mean(data, window)
    std = rolling_std(data, window)

    # Treat a (numerically) zero std as missing so we never divide by ~0.
    scale = np.maximum(1.0, mean.abs())
    zero_std = std <= _ZERO_STD_RELATIVE_TOL * scale
    n_zero = int(zero_std.to_numpy().sum())
    if n_zero:
        logger.debug("rolling_zscore: %d row(s) with zero rolling std set to NaN.", n_zero)
    std = std.mask(zero_std)  # mask(): replace values where condition is True with NaN

    return (data - mean) / std
