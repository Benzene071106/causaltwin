from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_both_regimes_without_errors():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 10  # operator view + 6 output tabs + 3 data sub-tabs
    at.radio(key="regime").set_value(1).run()
    assert not at.exception


def test_landing_and_head_to_head_read_results():
    """The headline strip and the tab-1 head-to-head table come from results/head_to_head.json."""
    import json
    s = json.loads((Path(APP).parent / "results" / "head_to_head.json").read_text())["summary"]
    r1 = s["regime 1 (method built here)"]
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    vals = [m.value for m in at.metric]
    assert f"{r1['causaltwin']['matched_oracle']} / {r1['episodes']}" in vals
    tables = [d.value for d in at.dataframe]
    h2h = next(t for t in tables if "condition" in t.columns)
    assert list(h2h["condition"]) == list(s)
    assert "SHAP" in h2h.columns and "CausalTwin" in h2h.columns
