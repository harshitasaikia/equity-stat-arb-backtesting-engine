"""Input checks, cleaning and date alignment for price data.

Rules this module enforces (project spec section 4):
    * ticker list must not be empty; start must be before end
    * rows sorted chronologically
    * duplicate timestamps removed (keeping the first) with a logged warning
    * NaN or non-positive prices are detected and reported. By default this
      raises an error. With ``drop_bad_rows=True`` the bad rows are dropped and
      logged. Prices are NEVER filled in (no forward-fill, no interpolation).
    * multiple tickers are aligned on the INTERSECTION of their dates, and
      the number of dropped rows is logged.

All errors raised here are ``DataValidationError``, a subclass of
``ValueError``, so callers can catch either.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

# The backtester trades at the open and marks to market at the close, so these
# two columns are the minimum every price table must have.
REQUIRED_PRICE_COLUMNS: tuple[str, ...] = ("Open", "Close")

# How many example dates to show in log/error messages.
_MAX_DATES_IN_MESSAGE = 5


class DataValidationError(ValueError):
    """Raised when input data or parameters fail validation."""


def _format_dates(index: pd.Index) -> str:
    """Show up to a few dates from an index, e.g. '2020-01-02, 2020-01-03 (+4 more)'."""
    shown = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in index[:_MAX_DATES_IN_MESSAGE]]
    extra = len(index) - len(shown)
    return ", ".join(shown) + (f" (+{extra} more)" if extra > 0 else "")


def validate_tickers(tickers: Sequence[str] | str) -> list[str]:
    """Check and normalise a ticker list.

    Accepts a single ticker string or a sequence of strings. Strips
    whitespace, upper-cases, and removes duplicates while keeping the original
    order.

    Raises:
        DataValidationError: if the list is empty or contains a blank or
            non-string entry.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    cleaned: list[str] = []
    for ticker in tickers:
        if not isinstance(ticker, str) or not ticker.strip():
            raise DataValidationError(f"Invalid ticker {ticker!r}: tickers must be non-empty strings.")
        ticker = ticker.strip().upper()
        if ticker not in cleaned:
            cleaned.append(ticker)
    if not cleaned:
        raise DataValidationError("Ticker list is empty: provide at least one ticker.")
    return cleaned


def validate_date_range(start: str | pd.Timestamp, end: str | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Parse two dates and check that start < end.

    Returns:
        (start, end) as pandas Timestamps.

    Raises:
        DataValidationError: if a date cannot be parsed or start >= end.
    """
    try:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
    except (ValueError, TypeError) as exc:
        raise DataValidationError(f"Could not parse dates start={start!r}, end={end!r}: {exc}") from exc
    if pd.isna(start_ts) or pd.isna(end_ts):
        raise DataValidationError(f"Dates must not be missing, got start={start!r}, end={end!r}.")
    if not start_ts < end_ts:
        raise DataValidationError(
            f"start ({start_ts:%Y-%m-%d}) must be before end ({end_ts:%Y-%m-%d})."
        )
    return start_ts, end_ts


def find_bad_prices(df: pd.DataFrame, columns: Sequence[str] = REQUIRED_PRICE_COLUMNS) -> pd.Series:
    """Flag rows where any of ``columns`` is NaN or <= 0.

    Returns:
        Boolean Series (same index as ``df``), True where the row is bad.

    Note: ``NaN <= 0`` evaluates to False in pandas, which is why NaNs are
    checked separately with ``isna()``.
    """
    values = df[list(columns)]
    return (values.isna() | (values <= 0)).any(axis=1)


def clean_price_frame(
    df: pd.DataFrame,
    name: str,
    required_columns: Sequence[str] = REQUIRED_PRICE_COLUMNS,
    drop_bad_rows: bool = False,
) -> pd.DataFrame:
    """Validate and clean one ticker's price table; return only the table.

    Same as ``clean_price_frame_with_report`` but without the list of
    dropped dates. See that function for the full description.
    """
    cleaned, _ = clean_price_frame_with_report(df, name, required_columns, drop_bad_rows)
    return cleaned


def clean_price_frame_with_report(
    df: pd.DataFrame,
    name: str,
    required_columns: Sequence[str] = REQUIRED_PRICE_COLUMNS,
    drop_bad_rows: bool = False,
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Validate and clean one ticker's price table.

    Steps, in order:
        1. check the table is not empty and has the required columns, all numeric
        2. make the index a timezone-naive DatetimeIndex named "Date"
        3. sort chronologically
        4. drop duplicate dates (keep first), with a warning
        5. detect NaN / non-positive prices: raise, or (if
           ``drop_bad_rows=True``) drop them, logging each dropped date

    Args:
        df: price table indexed by date (columns like Open, High, Low, Close).
        name: ticker name, used only in messages.
        required_columns: columns that must exist and must hold valid prices.
        drop_bad_rows: if True, drop rows with NaN/non-positive prices instead
            of raising. Dropping is logged; values are never filled in.

    Returns:
        (cleaned copy, dates dropped for invalid prices). The list is empty
        when nothing was dropped. The input is not modified.

    Raises:
        DataValidationError: on empty input, missing or non-numeric columns,
            unparseable dates, or bad prices when ``drop_bad_rows=False``.
    """
    if df is None or df.empty:
        raise DataValidationError(f"{name}: price table is empty.")

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"{name}: missing required column(s) {missing}. Found columns: {list(df.columns)}."
        )
    non_numeric = [c for c in required_columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise DataValidationError(f"{name}: column(s) {non_numeric} are not numeric.")

    out = df.copy()

    # 2. Dates
    if not isinstance(out.index, pd.DatetimeIndex):
        try:
            # Strict ISO format (YYYY-MM-DD...) so ambiguous dates like
            # 01/02/2020 are rejected instead of guessed.
            out.index = pd.to_datetime(out.index, format="ISO8601")
        except (ValueError, TypeError) as exc:
            raise DataValidationError(f"{name}: index could not be parsed as dates: {exc}") from exc
    if out.index.isna().any():
        raise DataValidationError(f"{name}: index contains missing dates (NaT).")
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index.name = "Date"

    # 3. Chronological order
    if not out.index.is_monotonic_increasing:
        logger.info("%s: rows were not in date order; sorting.", name)
        out = out.sort_index()

    # 4. Duplicate timestamps
    duplicated = out.index.duplicated(keep="first")
    if duplicated.any():
        logger.warning(
            "%s: removed %d duplicate timestamp(s), keeping the first occurrence: %s",
            name, int(duplicated.sum()), _format_dates(out.index[duplicated]),
        )
        out = out[~duplicated]

    # 5. NaN / non-positive prices
    bad = find_bad_prices(out, required_columns)
    dropped_dates: list[pd.Timestamp] = []
    if bad.any():
        if not drop_bad_rows:
            raise DataValidationError(
                f"{name}: {int(bad.sum())} row(s) with NaN or non-positive prices in "
                f"{list(required_columns)} on: {_format_dates(out.index[bad])}. "
                "Prices are never filled in automatically."
            )
        out, dropped_dates = drop_bad_price_rows(out, name, required_columns)

    return out, dropped_dates


def drop_bad_price_rows(
    df: pd.DataFrame, name: str, columns: Sequence[str] = REQUIRED_PRICE_COLUMNS
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Remove rows with NaN or non-positive prices, logging EACH dropped row.

    One warning line per dropped row, naming the ticker, the date and the
    offending values, e.g.::

        KO: dropped row 2020-03-10 (invalid price: Open=nan)

    Rows are removed, never filled in.

    Returns:
        (cleaned copy, list of dropped dates)

    Raises:
        DataValidationError: if every row is bad.
    """
    bad = find_bad_prices(df, columns)
    dropped_dates = list(df.index[bad])
    for day in dropped_dates:
        row = df.loc[day, list(columns)]
        problems = ", ".join(f"{col}={row[col]}" for col in columns if pd.isna(row[col]) or row[col] <= 0)
        logger.warning("%s: dropped row %s (invalid price: %s)", name, f"{day:%Y-%m-%d}", problems)
    out = df[~bad]
    if out.empty:
        raise DataValidationError(f"{name}: no valid rows left after dropping bad prices.")
    if dropped_dates:
        logger.warning("%s: dropped %d row(s) with invalid prices in total.", name, len(dropped_dates))
    return out, dropped_dates


def align_on_common_dates(frames: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Keep only the dates that every ticker has (intersection of indexes).

    Example: if KO has a price on 2020-03-10 but PEP does not, that date is
    dropped from both, rather than inventing a PEP price for it.

    Args:
        frames: ticker -> cleaned price table (unique, sorted DatetimeIndex).

    Returns:
        ticker -> table restricted to the common dates. Values are unchanged.

    Raises:
        DataValidationError: if ``frames`` is empty or there are no common dates.
    """
    if not frames:
        raise DataValidationError("No price tables to align.")

    common: pd.DatetimeIndex | None = None
    for df in frames.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common.sort_values()
    if len(common) == 0:
        raise DataValidationError(f"Tickers {list(frames)} have no dates in common.")

    aligned: dict[str, pd.DataFrame] = {}
    total_dropped = 0
    for name, df in frames.items():
        dropped = len(df) - len(common)
        total_dropped += dropped
        if dropped > 0:
            logger.warning("%s: dropped %d row(s) not shared by all tickers.", name, dropped)
        aligned[name] = df.loc[common]
    logger.info(
        "Aligned %d ticker(s) on %d common dates (%d row(s) dropped in total).",
        len(frames), len(common), total_dropped,
    )
    return aligned


def price_panel(frames: Mapping[str, pd.DataFrame], field: str = "Close") -> pd.DataFrame:
    """Combine one column from each ticker into a wide table (dates x tickers).

    The frames must already be aligned (identical indexes), so the result has
    no gaps. This prevents pandas from silently introducing NaNs, which would
    happen if differently-dated Series were combined.

    Raises:
        DataValidationError: if ``frames`` is empty, ``field`` is missing, or
            the indexes differ (call ``align_on_common_dates`` first).
    """
    if not frames:
        raise DataValidationError("No price tables given.")
    first_index = next(iter(frames.values())).index
    columns = {}
    for name, df in frames.items():
        if field not in df.columns:
            raise DataValidationError(f"{name}: column {field!r} not found.")
        if not df.index.equals(first_index):
            raise DataValidationError(
                "Price tables have different dates; call align_on_common_dates() first."
            )
        columns[name] = df[field]
    return pd.DataFrame(columns, index=first_index)
