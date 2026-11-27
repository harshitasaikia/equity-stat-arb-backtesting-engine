"""Tests for src/data_validation.py."""

import logging

import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    DataValidationError,
    align_on_common_dates,
    clean_price_frame,
    clean_price_frame_with_report,
    find_bad_prices,
    price_panel,
    validate_date_range,
    validate_tickers,
)


def make_frame(dates, opens, closes):
    return pd.DataFrame({"Open": opens, "Close": closes}, index=pd.to_datetime(dates))


@pytest.fixture
def good_frame():
    return make_frame(
        ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"],
        [10.0, 11.0, 12.0, 13.0],
        [10.5, 11.5, 12.5, 13.5],
    )


# ---------------------------------------------------------------- tickers / dates

def test_empty_ticker_list_raises():
    with pytest.raises(DataValidationError, match="empty"):
        validate_tickers([])


@pytest.mark.parametrize("bad", [[""], ["  "], ["KO", None], [123]])
def test_blank_or_non_string_ticker_raises(bad):
    with pytest.raises(DataValidationError):
        validate_tickers(bad)


def test_tickers_normalised_and_deduplicated():
    assert validate_tickers([" ko", "PEP", "KO"]) == ["KO", "PEP"]
    assert validate_tickers("spy") == ["SPY"]


def test_errors_are_value_errors():
    """DataValidationError subclasses ValueError so generic handlers catch it."""
    with pytest.raises(ValueError):
        validate_tickers([])


@pytest.mark.parametrize(
    "start,end", [("2020-01-02", "2020-01-02"), ("2021-01-01", "2020-01-01")]
)
def test_start_not_before_end_raises(start, end):
    with pytest.raises(DataValidationError, match="before"):
        validate_date_range(start, end)


def test_unparseable_date_raises():
    with pytest.raises(DataValidationError):
        validate_date_range("not-a-date", "2020-01-01")


def test_valid_date_range_returns_timestamps():
    start, end = validate_date_range("2020-01-01", "2020-12-31")
    assert start == pd.Timestamp("2020-01-01") and end == pd.Timestamp("2020-12-31")


# ---------------------------------------------------------------- clean_price_frame

def test_clean_frame_passes_good_data_unchanged(good_frame):
    out = clean_price_frame(good_frame, "X")
    pd.testing.assert_frame_equal(out, good_frame.rename_axis("Date"))
    assert out is not good_frame  # returns a copy


def test_unsorted_rows_are_sorted(good_frame):
    shuffled = good_frame.iloc[[2, 0, 3, 1]]
    out = clean_price_frame(shuffled, "X")
    assert out.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(out, good_frame.rename_axis("Date"))


def test_duplicate_dates_removed_with_warning(good_frame, caplog):
    dup = pd.concat([good_frame, good_frame.iloc[[1]] * 2])  # second copy has different values
    with caplog.at_level(logging.WARNING):
        out = clean_price_frame(dup, "X")
    assert len(out) == 4
    assert out.loc["2020-01-03", "Close"] == 11.5  # first occurrence kept
    assert "duplicate" in caplog.text


def test_missing_columns_raise(good_frame):
    with pytest.raises(DataValidationError, match="missing required column"):
        clean_price_frame(good_frame.drop(columns="Open"), "X")


def test_empty_frame_raises():
    with pytest.raises(DataValidationError, match="empty"):
        clean_price_frame(pd.DataFrame(columns=["Open", "Close"]), "X")


def test_non_numeric_column_raises(good_frame):
    bad = good_frame.astype({"Close": str})
    with pytest.raises(DataValidationError, match="not numeric"):
        clean_price_frame(bad, "X")


def test_nan_price_raises_and_names_the_date(good_frame):
    bad = good_frame.copy()
    bad.loc["2020-01-06", "Close"] = np.nan
    with pytest.raises(DataValidationError, match="2020-01-06"):
        clean_price_frame(bad, "X")


@pytest.mark.parametrize("value", [0.0, -5.0])
def test_non_positive_price_raises(good_frame, value):
    bad = good_frame.copy()
    bad.loc["2020-01-03", "Open"] = value
    with pytest.raises(DataValidationError, match="non-positive"):
        clean_price_frame(bad, "X")


def test_drop_bad_rows_drops_and_never_fills(good_frame, caplog):
    bad = good_frame.copy()
    bad.loc["2020-01-06", "Close"] = np.nan
    with caplog.at_level(logging.WARNING):
        out = clean_price_frame(bad, "X", drop_bad_rows=True)
    assert pd.Timestamp("2020-01-06") not in out.index
    assert len(out) == 3
    assert not out.isna().any().any()
    # remaining values untouched
    pd.testing.assert_frame_equal(out, good_frame.drop(pd.Timestamp("2020-01-06")).rename_axis("Date"))
    assert "X: dropped row 2020-01-06 (invalid price: Close=nan)" in caplog.text


def test_with_report_returns_dropped_dates(good_frame):
    bad = good_frame.copy()
    bad.loc["2020-01-03", "Open"] = 0.0
    bad.loc["2020-01-07", "Close"] = np.nan
    out, dropped = clean_price_frame_with_report(bad, "X", drop_bad_rows=True)
    assert dropped == [pd.Timestamp("2020-01-03"), pd.Timestamp("2020-01-07")]
    assert len(out) == 2

    _, none_dropped = clean_price_frame_with_report(good_frame, "X")
    assert none_dropped == []


def test_drop_bad_rows_all_bad_raises(good_frame):
    bad = good_frame.copy()
    bad["Close"] = np.nan
    with pytest.raises(DataValidationError, match="no valid rows"):
        clean_price_frame(bad, "X", drop_bad_rows=True)


def test_string_dates_converted_and_timezone_removed(good_frame):
    as_strings = good_frame.copy()
    as_strings.index = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    assert isinstance(clean_price_frame(as_strings, "X").index, pd.DatetimeIndex)

    tz_aware = good_frame.tz_localize("America/New_York")
    out = clean_price_frame(tz_aware, "X")
    assert out.index.tz is None


def test_unparseable_index_raises(good_frame):
    bad = good_frame.copy()
    bad.index = ["a", "b", "c", "d"]
    with pytest.raises(DataValidationError, match="dates"):
        clean_price_frame(bad, "X")


def test_find_bad_prices_mask(good_frame):
    df = good_frame.copy()
    df.iloc[0, 0] = np.nan
    df.iloc[2, 1] = -1.0
    assert find_bad_prices(df).tolist() == [True, False, True, False]


# ---------------------------------------------------------------- alignment

def test_alignment_uses_intersection_and_does_not_fill(caplog):
    a = make_frame(["2020-01-02", "2020-01-03", "2020-01-06"], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    b = make_frame(["2020-01-03", "2020-01-06", "2020-01-07"], [5.0, 6.0, 7.0], [5.0, 6.0, 7.0])
    with caplog.at_level(logging.INFO):
        aligned = align_on_common_dates({"A": a, "B": b})

    expected = pd.to_datetime(["2020-01-03", "2020-01-06"])
    for df in aligned.values():
        assert df.index.equals(expected)
        assert not df.isna().any().any()
    assert aligned["A"]["Close"].tolist() == [2.0, 3.0]
    assert aligned["B"]["Close"].tolist() == [5.0, 6.0]
    assert "2 row(s) dropped in total" in caplog.text


def test_alignment_no_common_dates_raises():
    a = make_frame(["2020-01-02"], [1.0], [1.0])
    b = make_frame(["2020-01-03"], [1.0], [1.0])
    with pytest.raises(DataValidationError, match="no dates in common"):
        align_on_common_dates({"A": a, "B": b})


def test_alignment_empty_input_raises():
    with pytest.raises(DataValidationError):
        align_on_common_dates({})


def test_price_panel_requires_aligned_frames(good_frame):
    other = good_frame.iloc[1:]
    with pytest.raises(DataValidationError, match="align"):
        price_panel({"A": good_frame, "B": other})

    panel = price_panel({"A": good_frame, "B": good_frame * 2}, field="Close")
    assert list(panel.columns) == ["A", "B"]
    assert panel["B"].tolist() == [21.0, 23.0, 25.0, 27.0]
