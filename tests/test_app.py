"""Smoke test of the Streamlit dashboard in OFFLINE synthetic mode (no internet).

streamlit.testing.v1.AppTest runs app.py as a script and records every
element it draws and any exception it raises.
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
# Must match app.SYNTHETIC. (Importing app.py would execute the whole dashboard.)
SYNTHETIC = "Offline synthetic sample (NOT real data)"


def run_synthetic_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["source"] = SYNTHETIC  # select the offline sample before the first run
    at.run()
    return at


def test_app_runs_offline_without_errors():
    at = run_synthetic_app()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert [t.label for t in at.tabs] == ["Pairs (flagship)", "Momentum vs SYN_BENCH", "Methodology"]
    assert any("SYNTHETIC DATA" in w.value for w in at.warning)


def test_app_reports_skipped_pair_and_shows_metrics():
    at = run_synthetic_app()
    assert any("SYN_INDEP_A/SYN_INDEP_B" in w.value for w in at.warning)  # beta <= 0 skip is reported
    tables = [df.value for df in at.dataframe]
    assert any("Out-of-sample (test, genuine)" in t.columns for t in tables)


def test_invalid_thresholds_show_error_not_crash():
    at = run_synthetic_app()
    at.sidebar.number_input[1].set_value(0.5)   # entry |z|
    at.sidebar.number_input[2].set_value(1.0)   # exit |z| above entry -> invalid
    at.run()
    assert not at.exception
    assert any("entry_z" in e.value for e in at.error)
