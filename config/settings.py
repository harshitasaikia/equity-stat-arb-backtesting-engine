"""All project defaults in one place.

Every other module imports its defaults from here, so changing a number here
changes it everywhere (CLI, dashboard, tests that use defaults).

The settings are grouped into small frozen dataclasses. ``frozen=True`` makes
an instance read-only after creation, so a config cannot be modified halfway
through a backtest by accident. Each class validates its own values in
``__post_init__`` (which dataclasses call automatically right after
``__init__``) and raises ``ValueError`` with a clear message if something is
inconsistent.

Assumption documented here (not a setting): cash earns 0% interest, and
short-sale proceeds earn no interest either.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CACHE_DIR: Path = DATA_DIR / "cache"     # downloaded Yahoo data (gitignored)
SAMPLE_DIR: Path = DATA_DIR / "sample"   # synthetic offline data (committed)
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------
TRADING_DAYS_PER_YEAR: int = 252

# Label used everywhere for pairs that are traded only because fewer than
# `min_pairs` passed the cointegration test (see PairsConfig).
EXPLORATORY_LABEL: str = "failed cointegration threshold: exploratory"


@dataclass(frozen=True)
class DataConfig:
    """Tickers and date ranges.

    The candidate pairs are *candidates*: they are not assumed to be
    cointegrated. Each pair is (A, B), and the hedge regression is A on B.
    ``test_end=None`` means "latest available data".
    """

    candidate_pairs: tuple[tuple[str, str], ...] = (
        ("KO", "PEP"),
        ("JPM", "BAC"),
        ("XOM", "CVX"),
        ("V", "MA"),
        ("HD", "LOW"),
    )
    momentum_universe: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "GOOGL", "JPM")
    benchmark: str = "SPY"
    train_start: str = "2015-01-01"
    train_end: str = "2022-12-31"
    test_start: str = "2023-01-01"
    test_end: str | None = None

    def __post_init__(self) -> None:
        if not self.candidate_pairs:
            raise ValueError("candidate_pairs must not be empty.")
        for pair in self.candidate_pairs:
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(f"Each pair must be two different tickers, got {pair!r}.")
        if not self.momentum_universe:
            raise ValueError("momentum_universe must not be empty.")
        if not self.benchmark:
            raise ValueError("benchmark must be a non-empty ticker.")

        train_start = pd.Timestamp(self.train_start)
        train_end = pd.Timestamp(self.train_end)
        test_start = pd.Timestamp(self.test_start)
        if not train_start < train_end:
            raise ValueError(f"train_start ({self.train_start}) must be before train_end ({self.train_end}).")
        if not train_end < test_start:
            raise ValueError(
                f"train_end ({self.train_end}) must be before test_start ({self.test_start}); "
                "training and test periods must not overlap."
            )
        if self.test_end is not None and not test_start < pd.Timestamp(self.test_end):
            raise ValueError(f"test_start ({self.test_start}) must be before test_end ({self.test_end}).")

    def all_tickers(self) -> list[str]:
        """Every ticker needed (pairs, momentum universe, benchmark), sorted, no duplicates."""
        tickers = {t for pair in self.candidate_pairs for t in pair}
        tickers.update(self.momentum_universe)
        tickers.add(self.benchmark)
        return sorted(tickers)


@dataclass(frozen=True)
class PairsConfig:
    """Pairs-trading signal and selection parameters.

    Signal rules (implemented in strategies.py, step 5):
        flat and z < -entry_z  -> long spread
        flat and z > +entry_z  -> short spread
        long spread exits when z >= -exit_z; short spread exits when z <= +exit_z
        |z| > stop_z while in a position -> stop-loss exit, no re-entry
        until |z| < entry_z again.
    """

    zscore_window: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.0
    stop_z: float = 4.0
    significance: float = 0.05   # Engle-Granger p-value threshold
    min_pairs: int = 2           # trade at least this many pairs (extras labelled exploratory)
    gross_exposure: float = 1.0  # gross notional at entry, as a multiple of allocated capital

    def __post_init__(self) -> None:
        if self.zscore_window < 2:
            raise ValueError(f"zscore_window must be >= 2 (a std needs 2+ points), got {self.zscore_window}.")
        if self.exit_z < 0:
            raise ValueError(f"exit_z must be >= 0, got {self.exit_z}.")
        if not self.entry_z > self.exit_z:
            raise ValueError(f"entry_z ({self.entry_z}) must be greater than exit_z ({self.exit_z}).")
        if not self.stop_z > self.entry_z:
            raise ValueError(f"stop_z ({self.stop_z}) must be greater than entry_z ({self.entry_z}).")
        if not 0 < self.significance < 1:
            raise ValueError(f"significance must be in (0, 1), got {self.significance}.")
        if self.min_pairs < 1:
            raise ValueError(f"min_pairs must be >= 1, got {self.min_pairs}.")
        if self.gross_exposure <= 0:
            raise ValueError(f"gross_exposure must be > 0, got {self.gross_exposure}.")


@dataclass(frozen=True)
class MomentumConfig:
    """Time-series momentum: hold an asset when its trailing return is positive."""

    lookback: int = 60

    def __post_init__(self) -> None:
        if self.lookback < 1:
            raise ValueError(f"lookback must be >= 1, got {self.lookback}.")


@dataclass(frozen=True)
class BacktestConfig:
    """Capital, costs and annualization used by the backtester and metrics."""

    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 10.0       # per leg, on traded notional
    borrow_fee_annual: float = 0.005         # on short notional, accrued daily
    risk_free_rate_annual: float = 0.0       # used for Sharpe / Sortino / alpha
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}.")
        if self.transaction_cost_bps < 0:
            raise ValueError(f"transaction_cost_bps must be >= 0, got {self.transaction_cost_bps}.")
        if self.borrow_fee_annual < 0:
            raise ValueError(f"borrow_fee_annual must be >= 0, got {self.borrow_fee_annual}.")
        if self.trading_days_per_year <= 0:
            raise ValueError(f"trading_days_per_year must be > 0, got {self.trading_days_per_year}.")

    @property
    def transaction_cost_rate(self) -> float:
        """Cost as a fraction of notional: 10 bp -> 0.001."""
        return self.transaction_cost_bps / 10_000.0

    @property
    def daily_borrow_rate(self) -> float:
        """Borrow fee charged per day on short notional: annual / days_per_year."""
        return self.borrow_fee_annual / self.trading_days_per_year


# Tickers of the offline SYNTHETIC sample dataset (data/sample/), laid out
# like the real configuration so the same pipeline runs on it. Not real data.
SYNTHETIC_DATA_CONFIG = DataConfig(
    candidate_pairs=(("SYN_COINT_A", "SYN_COINT_B"), ("SYN_INDEP_A", "SYN_INDEP_B")),
    momentum_universe=("SYN_MOM1", "SYN_MOM2", "SYN_MOM3", "SYN_MOM4", "SYN_MOM5"),
    benchmark="SYN_BENCH",
)
