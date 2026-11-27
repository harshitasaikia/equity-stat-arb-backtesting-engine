"""Load daily prices from Yahoo Finance (with a CSV cache) or from the
offline SYNTHETIC sample dataset.

Data treatment
--------------
Downloads use ``yfinance`` with ``auto_adjust=True``. Open/High/Low/Close are
then adjusted for splits AND dividends. In effect each dividend is treated as
reinvested in the price series, so the close-to-close return approximates a
total return. Yahoo can revise its adjusted history (e.g. after a new
dividend), so the same request made on different days can return slightly
different numbers. That is one reason downloads are cached.

Date convention
---------------
Our ``end`` date is INCLUSIVE. (yfinance's ``end`` is exclusive, so we pass
end + 1 day.) ``end=None`` means "latest available" and resolves to
yesterday. We never request today, because during market hours today's bar is
still incomplete.

Cache
-----
Each ticker is saved as ``data/cache/<TICKER>_<start>_<end>.csv`` with the raw
downloaded columns. A later request with the same ticker, start and end reads
the file instead of downloading. Validation runs every time the data is
loaded, whether from the cache or a fresh download.

Failures
--------
A failed or empty download raises ``DataDownloadError`` with a readable
message. Nothing falls back to fake data.

Invalid rows
------------
Real Yahoo data occasionally contains a row with a NaN or non-positive
price. ``load_prices`` DROPS such rows by default (project decision), logging
one warning per dropped row (ticker + date + bad value), and records them in
``LoadedPrices.dropped_dates`` so the total can be reported. Prices are never
filled in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from config.settings import CACHE_DIR, SAMPLE_DIR
from src.data_validation import (
    DataValidationError,
    clean_price_frame,
    clean_price_frame_with_report,
    validate_date_range,
    validate_tickers,
)

logger = logging.getLogger(__name__)

# Columns we keep from Yahoo (if present).
PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Volume")

SAMPLE_FILE_PREFIX = "synthetic_"

# Type of a "downloader": a function (ticker, start, end) -> raw price table.
Downloader = Callable[[str, pd.Timestamp, pd.Timestamp], pd.DataFrame]


class DataDownloadError(RuntimeError):
    """Raised when market data cannot be downloaded."""


@dataclass
class LoadedPrices:
    """Result of ``load_prices``.

    Attributes:
        frames: ticker -> cleaned price table (not yet aligned across tickers).
        dropped_dates: ticker -> dates removed because of NaN/non-positive
            prices. Every ticker loaded has an entry (possibly an empty list).
    """

    frames: dict[str, pd.DataFrame]
    dropped_dates: dict[str, list[pd.Timestamp]] = field(default_factory=dict)

    @property
    def total_dropped(self) -> int:
        """Total number of rows dropped for invalid prices, across all tickers."""
        return sum(len(dates) for dates in self.dropped_dates.values())


def resolve_end_date(end: str | pd.Timestamp | None, today: str | date | None = None) -> pd.Timestamp:
    """Turn the user's (inclusive) end date into a concrete Timestamp.

    ``None`` -> yesterday (the last completed trading day at most).
    ``today`` can be passed explicitly so tests do not depend on the clock.
    """
    if end is not None:
        return pd.Timestamp(end).normalize()
    today_ts = pd.Timestamp(today if today is not None else date.today()).normalize()
    return today_ts - pd.Timedelta(days=1)


def cache_path(ticker: str, start: pd.Timestamp, end: pd.Timestamp, cache_dir: Path = CACHE_DIR) -> Path:
    """Path of the cache file for one ticker and (inclusive) date range."""
    return Path(cache_dir) / f"{ticker}_{start:%Y-%m-%d}_{end:%Y-%m-%d}.csv"


def download_ticker(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Download one ticker's adjusted daily prices from Yahoo Finance.

    Args:
        ticker: e.g. "KO".
        start: first date (inclusive).
        end: last date (inclusive).

    Returns:
        DataFrame indexed by date with the available PRICE_COLUMNS
        (raw, not yet validated).

    Raises:
        DataDownloadError: if yfinance raises or returns no rows.
    """
    end_exclusive = end + pd.Timedelta(days=1)
    logger.info("Downloading %s from Yahoo Finance (%s to %s)...", ticker, f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}")
    try:
        raw = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end_exclusive.strftime("%Y-%m-%d"),
            auto_adjust=True,
            actions=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:  # yfinance can raise many different error types
        raise DataDownloadError(f"Download failed for {ticker}: {exc}") from exc

    if raw is None or raw.empty:
        raise DataDownloadError(
            f"No data returned for {ticker} between {start:%Y-%m-%d} and {end:%Y-%m-%d}. "
            "Check the ticker symbol, the dates and your internet connection."
        )

    # yfinance returns two-level columns like ("Close", "KO"); keep the first level.
    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.copy()
        raw.columns = raw.columns.get_level_values(0)

    kept = [c for c in PRICE_COLUMNS if c in raw.columns]
    df = raw[kept].copy()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    return df


def read_price_csv(path: Path) -> pd.DataFrame:
    """Read a price CSV with a "Date" column into a date-indexed DataFrame."""
    try:
        return pd.read_csv(path, index_col="Date", parse_dates=True)
    except ValueError as exc:  # e.g. no "Date" column
        raise DataValidationError(f"Could not read price file {path}: {exc}") from exc


def load_prices(
    tickers: Sequence[str] | str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    cache_dir: Path = CACHE_DIR,
    use_cache: bool = True,
    drop_bad_rows: bool = True,
    downloader: Downloader = download_ticker,
    today: str | date | None = None,
) -> LoadedPrices:
    """Load validated daily prices for one or more tickers.

    For each ticker: read the cache file if it exists (and ``use_cache``),
    otherwise download and write the cache. Then validate with
    ``clean_price_frame_with_report``. Dates are NOT aligned across tickers
    here; call ``data_validation.align_on_common_dates`` on ``result.frames``.

    Args:
        tickers: one ticker or a list.
        start: first date (inclusive).
        end: last date (inclusive); None = latest available (yesterday).
        cache_dir: where cache CSVs live.
        use_cache: False forces a fresh download (the cache is overwritten).
        drop_bad_rows: True (default) drops rows with NaN/non-positive prices
            and logs each one; False raises an error instead.
        downloader: function that fetches one ticker. Defaults to Yahoo; tests
            pass a fake function so they never need the internet.
        today: override "today" for resolving ``end=None`` (for tests).

    Returns:
        LoadedPrices with the cleaned tables and the dropped dates.

    Raises:
        DataValidationError: bad tickers/dates, or bad data (missing columns,
            all rows invalid, or invalid rows with ``drop_bad_rows=False``).
        DataDownloadError: a download failed.
    """
    tickers = validate_tickers(tickers)
    start_ts, end_ts = validate_date_range(start, resolve_end_date(end, today))
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    result = LoadedPrices(frames={})
    for ticker in tickers:
        path = cache_path(ticker, start_ts, end_ts, cache_dir)
        if use_cache and path.exists():
            logger.info("%s: using cached file %s", ticker, path.name)
            raw = read_price_csv(path)
        else:
            raw = downloader(ticker, start_ts, end_ts)
            raw.to_csv(path, index_label="Date")
            logger.info("%s: downloaded %d rows, cached to %s", ticker, len(raw), path.name)
        frame, dropped = clean_price_frame_with_report(raw, ticker, drop_bad_rows=drop_bad_rows)
        result.frames[ticker] = frame
        result.dropped_dates[ticker] = dropped
    if result.total_dropped:
        logger.warning("Dropped %d row(s) with invalid prices across all tickers.", result.total_dropped)
    return result


def list_sample_tickers(sample_dir: Path = SAMPLE_DIR) -> list[str]:
    """Tickers available in the synthetic sample folder (from file names)."""
    return sorted(
        p.stem[len(SAMPLE_FILE_PREFIX):] for p in Path(sample_dir).glob(f"{SAMPLE_FILE_PREFIX}*.csv")
    )


def load_sample_prices(
    tickers: Sequence[str] | str | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    sample_dir: Path = SAMPLE_DIR,
) -> dict[str, pd.DataFrame]:
    """Load the offline SYNTHETIC dataset (not real market data).

    Args:
        tickers: which synthetic tickers (e.g. "SYN_COINT_A"); None = all.
        start, end: optional inclusive date filter. If both are given,
            start must be before end.
        sample_dir: folder holding ``synthetic_<TICKER>.csv`` files.

    Returns:
        dict ticker -> cleaned price table.

    Raises:
        FileNotFoundError: a requested ticker has no sample file.
        DataValidationError: bad dates or bad data.
    """
    available = list_sample_tickers(sample_dir)
    tickers = available if tickers is None else validate_tickers(tickers)
    if not tickers:
        raise FileNotFoundError(f"No synthetic sample files found in {sample_dir}.")
    missing = [t for t in tickers if t not in available]
    if missing:
        raise FileNotFoundError(f"No synthetic sample file for {missing}. Available: {available}.")
    if start is not None and end is not None:
        validate_date_range(start, end)

    logger.info("Loading SYNTHETIC sample data for %s (not real market data).", tickers)
    frames: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = clean_price_frame(read_price_csv(Path(sample_dir) / f"{SAMPLE_FILE_PREFIX}{ticker}.csv"), ticker)
        df = df.loc[start:end]  # label slicing on a date index; None means "no limit"
        if df.empty:
            raise DataValidationError(f"{ticker}: no sample data between {start} and {end}.")
        frames[ticker] = df
    return frames
