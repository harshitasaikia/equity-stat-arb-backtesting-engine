"""Write the SYNTHETIC offline sample dataset to data/sample/.

Usage (from the project root):
    python scripts/make_sample_data.py

Every file is named ``synthetic_<TICKER>.csv`` and every ticker starts with
``SYN_`` so it can never be mistaken for real market data. Each CSV has the
columns Date, Open, Close (one row per business day).

Contents:
    SYN_COINT_A / SYN_COINT_B   cointegrated by construction (beta = 1.5)
    SYN_INDEP_A / SYN_INDEP_B   independent random walks (not cointegrated)
    SYN_MOM1 ... SYN_MOM5       independent random walks (momentum universe)
    SYN_BENCH                   independent random walk (benchmark stand-in)

The dates span 2015-2024 so the default training (2015-2022) and test
(2023+) periods can both be exercised offline. All seeds are fixed, so running
this script twice produces identical files.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

# Running `python scripts/make_sample_data.py` puts scripts/ (not the project
# root) on Python's import path, so add the root to be able to import src/config.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import SAMPLE_DIR  # noqa: E402
from src.synthetic import (  # noqa: E402
    make_cointegrated_pair,
    make_independent_random_walks,
    make_open_prices,
)

logger = logging.getLogger(__name__)

SAMPLE_START = "2015-01-02"
SAMPLE_END = "2024-12-31"
N_DAYS = len(pd.bdate_range(SAMPLE_START, SAMPLE_END))

# Smaller step sizes than the test defaults so these ~10-year random walks
# stay well above zero.
STEP_STD = 0.5


def build_sample_closes() -> pd.DataFrame:
    """Return one DataFrame of synthetic close prices, one column per ticker."""
    coint = make_cointegrated_pair(
        seed=42, n_days=N_DAYS, alpha=10.0, beta=1.5, b_step_std=STEP_STD, start=SAMPLE_START
    ).rename(columns={"A": "SYN_COINT_A", "B": "SYN_COINT_B"})
    indep = make_independent_random_walks(
        seed=7, n_days=N_DAYS, step_std=STEP_STD,
        names=["SYN_INDEP_A", "SYN_INDEP_B"], start=SAMPLE_START,
    )
    momentum = make_independent_random_walks(
        seed=2024, n_days=N_DAYS, n_series=5, step_std=STEP_STD,
        names=[f"SYN_MOM{i}" for i in range(1, 6)], start=SAMPLE_START,
    )
    bench = make_independent_random_walks(
        seed=99, n_days=N_DAYS, n_series=1, step_std=STEP_STD,
        names=["SYN_BENCH"], start=SAMPLE_START,
    )
    return pd.concat([coint, indep, momentum, bench], axis=1)


def write_sample_data(out_dir: Path = SAMPLE_DIR) -> list[Path]:
    """Build the synthetic dataset and write one CSV per ticker. Returns the paths."""
    closes = build_sample_closes()
    opens = make_open_prices(closes, seed=1000)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for ticker in closes.columns:
        df = pd.DataFrame({"Open": opens[ticker], "Close": closes[ticker]})
        path = out_dir / f"synthetic_{ticker}.csv"
        df.to_csv(path, index_label="Date", float_format="%.6f")
        paths.append(path)
        logger.info(
            "Wrote %s (%d rows, close min %.2f / max %.2f)",
            path.name, len(df), df["Close"].min(), df["Close"].max(),
        )
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    paths = write_sample_data()
    logger.info("Wrote %d SYNTHETIC sample files to %s", len(paths), SAMPLE_DIR)


if __name__ == "__main__":
    main()
