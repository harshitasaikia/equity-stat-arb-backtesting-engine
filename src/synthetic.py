"""Deterministic synthetic price generators.

These are used for (1) unit tests, where we need data with *known* properties
(e.g. a known hedge ratio beta), and (2) the offline sample dataset in
``data/sample/``. None of this is real market data.

Determinism: every generator takes a ``seed`` and creates its own
``numpy.random.default_rng(seed)``. The same seed always gives exactly the
same numbers, so tests are reproducible. We never touch NumPy's global random
state.

Dates are plain business days from ``pandas.bdate_range`` (Monday-Friday).
That ignores exchange holidays, which is fine for synthetic data.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_START = "2015-01-02"


def _business_days(n_days: int, start: str) -> pd.DatetimeIndex:
    """Return ``n_days`` consecutive business days starting at ``start``."""
    return pd.bdate_range(start=start, periods=n_days, name="Date")


def _check_n_days(n_days: int) -> None:
    if n_days < 2:
        raise ValueError(f"n_days must be >= 2, got {n_days}.")


def _check_positive(df: pd.DataFrame, what: str) -> None:
    """Raise if any generated price is <= 0 (would make returns meaningless)."""
    if (df <= 0).any().any():
        raise ValueError(
            f"{what}: generated a non-positive price (min = {df.min().min():.4f}). "
            "Use a different seed, a higher start price or a smaller step size."
        )


def random_walk(
    rng: np.random.Generator, n_days: int, start_price: float, step_std: float
) -> np.ndarray:
    """Additive Gaussian random walk.

    Formula:
        P_t = P_0 + sum_{k=1..t} e_k,   e_k ~ N(0, step_std^2) i.i.d.

    The first value already includes one shock (P_1 = P_0 + e_1), so the
    output has ``n_days`` values and none of them equals ``start_price``
    exactly.
    """
    if step_std <= 0:
        raise ValueError(f"step_std must be > 0, got {step_std}.")
    return start_price + np.cumsum(rng.normal(0.0, step_std, size=n_days))


def ar1_noise(rng: np.random.Generator, n_days: int, phi: float, noise_std: float) -> np.ndarray:
    """Stationary AR(1) process.

    Formula:
        u_t = phi * u_{t-1} + eta_t,   eta_t ~ N(0, noise_std^2),   |phi| < 1

    |phi| < 1 is what makes it stationary (mean-reverting to 0). Its long-run
    standard deviation is noise_std / sqrt(1 - phi^2). We draw u_0 from that
    long-run distribution so the series is stationary from the first day.
    """
    if not abs(phi) < 1:
        raise ValueError(f"|phi| must be < 1 for a stationary AR(1), got phi={phi}.")
    if noise_std <= 0:
        raise ValueError(f"noise_std must be > 0, got {noise_std}.")
    eta = rng.normal(0.0, noise_std, size=n_days)
    u = np.empty(n_days)
    u[0] = eta[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n_days):
        u[t] = phi * u[t - 1] + eta[t]
    return u


def make_cointegrated_pair(
    seed: int = 42,
    n_days: int = 1000,
    alpha: float = 10.0,
    beta: float = 1.5,
    b_start: float = 100.0,
    b_step_std: float = 1.0,
    ar_phi: float = 0.8,
    noise_std: float = 1.0,
    start: str = DEFAULT_START,
) -> pd.DataFrame:
    """Two price series that are cointegrated by construction.

    Formula:
        B_t = random walk (non-stationary)
        A_t = alpha + beta * B_t + u_t,   u_t = stationary AR(1) noise

    Both A and B wander (are non-stationary), but A - alpha - beta*B = u is
    stationary. That is exactly the definition of cointegration, and alpha and
    beta are known, so tests can check that OLS recovers them.

    Returns:
        DataFrame indexed by business date with columns ``"A"`` and ``"B"``.
    """
    _check_n_days(n_days)
    rng = np.random.default_rng(seed)
    b = random_walk(rng, n_days, b_start, b_step_std)
    u = ar1_noise(rng, n_days, ar_phi, noise_std)
    a = alpha + beta * b + u
    df = pd.DataFrame({"A": a, "B": b}, index=_business_days(n_days, start))
    _check_positive(df, "make_cointegrated_pair")
    return df


def make_independent_random_walks(
    seed: int = 7,
    n_days: int = 1000,
    n_series: int = 2,
    start_price: float = 100.0,
    step_std: float = 1.0,
    names: list[str] | None = None,
    start: str = DEFAULT_START,
) -> pd.DataFrame:
    """Independent random walks (NOT cointegrated by construction).

    Formula (for each series i, with independent shocks):
        P_{i,t} = start_price + sum_{k=1..t} e_{i,k},   e ~ N(0, step_std^2)

    Note: two independent random walks can still *look* cointegrated in a
    finite sample by chance (about 5% of seeds at a 5% test level). Tests
    therefore use a fixed seed.

    Returns:
        DataFrame indexed by business date. Columns are ``names`` if given,
        otherwise ``"A", "B"`` for two series, or ``"S1", "S2", ...``.
    """
    _check_n_days(n_days)
    if n_series < 1:
        raise ValueError(f"n_series must be >= 1, got {n_series}.")
    if names is None:
        names = ["A", "B"] if n_series == 2 else [f"S{i + 1}" for i in range(n_series)]
    if len(names) != n_series:
        raise ValueError(f"Got {len(names)} names for {n_series} series.")

    rng = np.random.default_rng(seed)
    data = {name: random_walk(rng, n_days, start_price, step_std) for name in names}
    df = pd.DataFrame(data, index=_business_days(n_days, start))
    _check_positive(df, "make_independent_random_walks")
    return df


def make_open_prices(close: pd.DataFrame, seed: int, overnight_std: float = 0.002) -> pd.DataFrame:
    """Synthetic open prices to go with a table of close prices.

    The backtester trades at the open of day t+1, so the sample data needs
    opens as well as closes.

    Formula:
        Open_0 = Close_0
        Open_t = Close_{t-1} * (1 + g_t),   g_t ~ N(0, overnight_std^2)

    i.e. each day opens near the previous close with a small overnight gap.

    Returns:
        DataFrame with the same index and columns as ``close``.
    """
    if close.empty:
        raise ValueError("close must not be empty.")
    if overnight_std < 0:
        raise ValueError(f"overnight_std must be >= 0, got {overnight_std}.")
    rng = np.random.default_rng(seed)
    gaps = rng.normal(0.0, overnight_std, size=close.shape)
    opens = close.shift(1) * (1.0 + gaps)
    opens.iloc[0] = close.iloc[0]
    _check_positive(opens, "make_open_prices")
    return opens


def make_tiny_price_series() -> pd.Series:
    """Six hand-made closing prices for checking return calculations by hand.

    Prices are chosen so each daily simple return is a round number:

        day  price      simple return
        1    100.0      NaN  (no previous day)
        2    102.0      +2%   (102 / 100 - 1)
        3     96.9      -5%   (96.9 / 102 - 1)
        4     96.9       0%
        5    101.745    +5%   (101.745 / 96.9 - 1)
        6     99.7101   -2%   (99.7101 / 101.745 - 1)
    """
    prices = [100.0, 102.0, 96.9, 96.9, 101.745, 99.7101]
    return pd.Series(prices, index=_business_days(len(prices), DEFAULT_START), name="TINY")
