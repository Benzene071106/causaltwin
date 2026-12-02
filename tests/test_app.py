import json
import re
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "views").glob("*.py"))


@pytest.fixture(scope="module")
def at():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_every_page_runs_in_both_regimes(at):
    assert not at.exception
    assert len(PAGES) == 11
    for regime in (0, 1):
        for p in PAGES:
            at.switch_page(p).run()
            at.radio(key="regime").set_value(regime).run()
            assert not at.exception, (regime, p, [e.message for e in at.exception])


def test_every_page_file_is_in_the_navigation():
    src = (ROOT / "app.py").read_text()
    registered = set(re.findall(r'page\("([a-z_0-9]+\.py)"', src))
    assert registered == {Path(p).name for p in PAGES}


def test_dashboard_and_head_to_head_read_results():
    """The dashboard KPIs and the head-to-head table come from results/head_to_head.json."""
    s = json.loads((ROOT / "results" / "head_to_head.json").read_text())["summary"]
    r1 = s["regime 1 (method built here)"]
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    vals = [m.value for m in at.metric]
    assert f"{r1['causaltwin']['matched_oracle']} / {r1['episodes']}" in vals
    at.switch_page("views/discovery.py").run()
    tables = [d.value for d in at.dataframe]
    h2h = next(t for t in tables if "condition" in t.columns)
    assert list(h2h["condition"]) == list(s)
    assert "SHAP" in h2h.columns and "CausalTwin" in h2h.columns


def test_regime_survives_page_switch_and_icon_only_sidebar():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.radio(key="regime").set_value(1).run()
    at.switch_page("views/what_if.py").run()
    assert at.session_state["regime"] == 1
    at.button(key="collapse_sidebar").click().run()
    assert at.session_state["compact"] is True
    assert not at.radio  # workspace hidden in icon-only mode
    at.switch_page("views/recommendation.py").run()
    assert at.session_state["regime"] == 1 and not at.exception
    at.button(key="expand_sidebar").click().run()
    assert at.session_state["compact"] is False
    assert at.radio(key="regime").value == 1


def test_what_if_empty_state_and_simulator_check():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/what_if.py").run()
    for s in at.slider:
        s.set_value(0.0)
    at.run()
    assert any("All setpoints are at nominal" in m.value for m in at.markdown)
    btn = next(b for b in at.button if b.label.startswith("Check this prediction"))
    assert btn.disabled
    at.slider(key="wi_load").set_value(-10.0).run()
    next(b for b in at.button if b.label.startswith("Check this prediction")).click().run()
    assert not at.exception
    assert any("The twin predicted" in s.value for s in at.success)


def test_theme_is_dark_with_brief_colours():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    t = cfg["theme"]
    assert t["base"] == "dark"
    assert t["backgroundColor"].upper() == "#0B0F19"
    assert t["secondaryBackgroundColor"].upper() == "#161E2D"
    assert cfg["theme"]["sidebar"]["backgroundColor"].upper() == "#111827"
    assert "Inter" in t["font"]


def test_components_escape_html():
    from ctui import components as C
    out = C._md("<script>x</script> **bold**")
    assert "<script>" not in out and "<b>bold</b>" in out
    assert "&lt;b&gt;" in C.badge("<b>")
