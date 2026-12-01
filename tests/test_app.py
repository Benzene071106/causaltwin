from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_both_regimes_without_errors():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 10  # operator view + 6 output tabs + 3 data sub-tabs
    at.radio(key="regime").set_value(1).run()
    assert not at.exception
