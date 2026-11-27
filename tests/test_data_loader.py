"""Tests for src/data_loader.py. No test touches the internet."""

import logging

import numpy as np
import pandas as pd
import pytest

import src.data_loader as data_loader
from src.data_loader import (
    DataDownloadError,
    cache_path,
    download_ticker,
    list_sample_tickers,
    load_prices,
    load_sample_prices,
    resolve_end_date,
)
from src.data_validation import DataValidationError


def fake_prices(start, end):
    dates = pd.bdate_range(start, end, name="Date")
    n = len(dates)
    return pd.DataFrame(
        {"Open": [100.0 + i for i in range(n)], "Close": [100.5 + i for i in range(n)]}, index=dates
    )


class CountingDownloader:
    """Fake downloader that records how often it is called."""

    def __init__(self):
        self.calls = []

    def __call__(self, ticker, start, end):
        self.calls.append((ticker, start, end))
        return fake_prices(start, end)


# ---------------------------------------------------------------- dates / paths

def test_resolve_end_none_is_yesterday():
    assert resolve_end_date(None, today="2024-05-10") == pd.Timestamp("2024-05-09")


def test_resolve_explicit_end_kept():
    assert resolve_end_date("2022-12-31") == pd.Timestamp("2022-12-31")


def test_cache_path_format(tmp_path):
    p = cache_path("KO", pd.Timestamp("2015-01-01"), pd.Timestamp("2022-12-31"), tmp_path)
    assert p == tmp_path / "KO_2015-01-01_2022-12-31.csv"


# ---------------------------------------------------------------- load_prices + cache

def test_load_prices_downloads_then_uses_cache(tmp_path):
    downloader = CountingDownloader()
    first = load_prices(["KO", "PEP"], "2020-01-01", "2020-03-31", cache_dir=tmp_path, downloader=downloader)
    assert len(downloader.calls) == 2
    assert (tmp_path / "KO_2020-01-01_2020-03-31.csv").exists()

    second = load_prices(["KO", "PEP"], "2020-01-01", "2020-03-31", cache_dir=tmp_path, downloader=downloader)
    assert len(downloader.calls) == 2  # no new downloads
    for t in ("KO", "PEP"):
        pd.testing.assert_frame_equal(first.frames[t], second.frames[t], check_freq=False)
    assert first.total_dropped == 0
    assert first.dropped_dates == {"KO": [], "PEP": []}


def test_use_cache_false_forces_download(tmp_path):
    downloader = CountingDownloader()
    load_prices("KO", "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=downloader)
    load_prices("KO", "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=downloader, use_cache=False)
    assert len(downloader.calls) == 2


def test_single_ticker_string_supported(tmp_path):
    loaded = load_prices("ko", "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=CountingDownloader())
    assert list(loaded.frames) == ["KO"]


def test_end_none_resolves_to_yesterday_in_request(tmp_path):
    downloader = CountingDownloader()
    load_prices("KO", "2024-01-01", None, cache_dir=tmp_path, downloader=downloader, today="2024-02-01")
    assert downloader.calls[0][2] == pd.Timestamp("2024-01-31")


def test_load_prices_validates_inputs(tmp_path):
    with pytest.raises(DataValidationError):
        load_prices([], "2020-01-01", "2020-12-31", cache_dir=tmp_path, downloader=CountingDownloader())
    with pytest.raises(DataValidationError):
        load_prices("KO", "2020-12-31", "2020-01-01", cache_dir=tmp_path, downloader=CountingDownloader())


def bad_row_downloader(ticker, start, end):
    """Fake data with invalid prices: KO has 2 bad rows, PEP has 1."""
    df = fake_prices(start, end)
    if ticker == "KO":
        df.iloc[3, df.columns.get_loc("Close")] = np.nan   # 2020-01-06
        df.iloc[5, df.columns.get_loc("Open")] = -1.0      # 2020-01-08
    else:
        df.iloc[7, df.columns.get_loc("Open")] = 0.0       # 2020-01-10
    return df


def test_invalid_rows_dropped_by_default_and_counted(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        loaded = load_prices(
            ["KO", "PEP"], "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=bad_row_downloader
        )
    assert loaded.dropped_dates["KO"] == [pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-08")]
    assert loaded.dropped_dates["PEP"] == [pd.Timestamp("2020-01-10")]
    assert loaded.total_dropped == 3

    ko = loaded.frames["KO"]
    assert pd.Timestamp("2020-01-06") not in ko.index
    assert len(ko) == len(fake_prices("2020-01-01", "2020-01-31")) - 2
    assert not ko.isna().any().any()  # dropped, not filled

    # One log line per dropped row, naming ticker and date
    assert "KO: dropped row 2020-01-06 (invalid price: Close=nan)" in caplog.text
    assert "KO: dropped row 2020-01-08 (invalid price: Open=-1.0)" in caplog.text
    assert "PEP: dropped row 2020-01-10 (invalid price: Open=0.0)" in caplog.text
    assert "Dropped 3 row(s) with invalid prices across all tickers" in caplog.text


def test_invalid_rows_raise_when_dropping_disabled(tmp_path):
    with pytest.raises(DataValidationError, match="NaN"):
        load_prices(
            "KO", "2020-01-01", "2020-01-31", cache_dir=tmp_path,
            downloader=bad_row_downloader, drop_bad_rows=False,
        )


def test_invalid_rows_in_cached_file_are_also_dropped(tmp_path):
    """Validation runs on cache reads too, not just fresh downloads."""
    load_prices("KO", "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=bad_row_downloader)
    loaded = load_prices("KO", "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=CountingDownloader())
    assert loaded.total_dropped == 2


def test_failed_download_raises_clear_error_and_writes_no_cache(tmp_path):
    def failing(ticker, start, end):
        raise DataDownloadError(f"Download failed for {ticker}: network down")

    with pytest.raises(DataDownloadError, match="network down"):
        load_prices("KO", "2020-01-01", "2020-01-31", cache_dir=tmp_path, downloader=failing)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- download_ticker (yfinance stubbed)

def test_download_ticker_flattens_columns_and_passes_options(monkeypatch):
    captured = {}
    dates = pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-03"]), name="Date")
    columns = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["KO"]])
    stub = pd.DataFrame([[1.0, 2.0, 0.5, 1.1, 100], [1.2, 2.1, 0.6, 1.0, 200]], index=dates, columns=columns)

    def fake_download(ticker, **kwargs):
        captured.update(kwargs)
        return stub

    monkeypatch.setattr(data_loader.yf, "download", fake_download)
    df = download_ticker("KO", pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"))

    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert captured["auto_adjust"] is True
    assert captured["end"] == "2020-01-04"  # inclusive end -> exclusive end + 1 day
    assert df.loc["2020-01-02", "Open"] == 1.1


def test_download_ticker_empty_result_raises(monkeypatch):
    monkeypatch.setattr(data_loader.yf, "download", lambda ticker, **kw: pd.DataFrame())
    with pytest.raises(DataDownloadError, match="No data returned"):
        download_ticker("NOPE", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01"))


def test_download_ticker_exception_wrapped(monkeypatch):
    def boom(ticker, **kw):
        raise ConnectionError("no internet")

    monkeypatch.setattr(data_loader.yf, "download", boom)
    with pytest.raises(DataDownloadError, match="no internet"):
        download_ticker("KO", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01"))


# ---------------------------------------------------------------- synthetic sample

def test_sample_tickers_listed():
    tickers = list_sample_tickers()
    assert "SYN_COINT_A" in tickers and "SYN_BENCH" in tickers
    assert all(t.startswith("SYN_") for t in tickers)


def test_load_sample_prices_with_date_filter():
    frames = load_sample_prices(["SYN_COINT_A", "SYN_COINT_B"], start="2023-01-01", end="2023-12-31")
    for df in frames.values():
        assert df.index.min() >= pd.Timestamp("2023-01-01")
        assert df.index.max() <= pd.Timestamp("2023-12-31")
        assert {"Open", "Close"} <= set(df.columns)


def test_load_sample_unknown_ticker_raises():
    with pytest.raises(FileNotFoundError, match="KO"):
        load_sample_prices(["KO"])
