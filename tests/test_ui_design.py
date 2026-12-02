"""Unit tests for the premium UI layer: design tokens, components, chart helpers and the
presentation-side views of the twin (ctui/insight.py). Presentation must never invent
numbers, so the insight tests recompute each value from the twin and compare."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from causaltwin import twin
from ctui import components as C
from ctui import data as D
from ctui import insight as I
from ctui import theme

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


# ------------------------------------------------------------------ tokens and CSS
def test_css_has_no_blank_lines():
    # markdown ends an HTML block at a blank line and would print the rest of the CSS as text
    for css in (theme.CSS, theme.COMPACT_CSS):
        assert all(line.strip() for line in css.splitlines())
        assert css.count("<style>") == css.count("</style>") == 1


def test_status_colours_are_distinct_and_semantic():
    cols = {theme.GOOD, theme.BAD, theme.WARN, theme.UP, theme.DOWN, theme.ACCENT}
    assert len(cols) == 6
    assert theme.rgba("#FF0000", 0.5) == "rgba(255,0,0,0.5)"


def test_plotly_template_is_default():
    import plotly.io as pio
    assert pio.templates.default == theme.TEMPLATE_NAME
    assert pio.templates[theme.TEMPLATE_NAME].layout.font.family.startswith("Geist")


# ------------------------------------------------------------------ components
def test_sparkline_scales_real_values():
    svg = C.sparkline([1, 2, 3, 2, 1], w=100, h=20, marks=[2])
    assert svg.startswith("<svg") and "path" in svg and theme.BAD in svg
    assert C.sparkline([5]) == ""               # one point is not a line
    assert C.sparkline([1, float("nan"), 2]).startswith("<svg")


def test_gauge_clamps_and_labels():
    g = C.gauge(1.7, "81%", "steps", theme.GOOD)
    assert "81%" in g and "steps" in g
    full = re.search(r"--len:([\d.]+)", g).group(1)
    g2 = C.gauge(1.0, "x", "y", theme.GOOD)
    assert re.search(r"--len:([\d.]+)", g2).group(1) == full   # clamped to 1


def test_feed_chips_and_kv_escape_html():
    assert "<script>" not in C.feed([("bad", "<script>", "d", "w")])
    assert "<img" not in C.chips([("cause", "t", "<img src=x>", "why", "v")])
    assert "&lt;b&gt;" in C.kv([("k", "<b>")])


def test_range_bar_positions_band_and_point():
    h = C.range_bar(40, 50, 60, 100, target=50)
    assert "left:40.0%" in h and "width:20.0%" in h and "left:50.0%" in h
    assert "90% range 40%–60%" in h


def test_path_row_uses_risk_colours():
    up = C.path_row(["load", "motor_temp", "bearing_stress"], "bearing_stress", 0.6, 0.6)
    down = C.path_row(["coolant_flow", "bearing_stress"], "bearing_stress", -0.3, 0.6)
    assert theme.UP in up and "width:100%" in up and "kpi" in up
    assert theme.DOWN in down and "width:50%" in down


def test_graph_template_is_safe_against_script_injection(monkeypatch):
    captured = {}
    monkeypatch.setattr(C.st, "iframe", lambda h, height: captured.update(h=h))
    C.causal_graph([{"id": "a", "label": "</script><script>alert(1)</script>", "role": "state", "col": 0, "row": 0}],
                   [], height=300)
    h = captured["h"]
    assert "</script><script>alert(1)" not in h
    data = h.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data.replace("<\\/", "</"))["nodes"][0]["label"].startswith("</script>")


# ------------------------------------------------------------------ insight == the twin's own numbers
@pytest.mark.parametrize("R", [0, 1])
def test_graph_payload_matches_discovery(R):
    nodes, edges = I.graph_payload(R)
    truth, disc = D.load()[1], D.load()[2]
    stable = {(e["source"], e["target"], e["lag"]) for e in disc["regimes"][R]["bootstrap_confidence"]
              if e["confidence"] >= 0.9 and not e["self_lag"]}
    got = {(e["source"], e["target"], e["lag"]) for e in edges if e.get("kind") != "outcome"}
    assert got == stable
    ids = {n["id"] for n in nodes}
    assert set(truth["variables"]) <= ids and "__failure__" in ids
    kpi = next(n for n in nodes if n["id"] == truth["kpi"])
    fail = next(n for n in nodes if n["id"] == "__failure__")
    assert fail["col"] == kpi["col"] + 1
    assert fail["value"] == f"{100 * D.baseline_risk(R):.1f}%"
    # every edge goes left to right in the layout
    col = {n["id"]: n["col"] for n in nodes}
    assert all(col[e["target"]] > col[e["source"]] for e in edges)
    # node values are recorded data in physical units
    _, _, seg = D.fitted_twin(R)
    v = truth["variables"][1]
    n = next(n for n in nodes if n["id"] == v)
    assert n["value"] == pytest.approx(float(I.physical(v, seg[v].iloc[-160:].to_numpy()[-20:]).mean()))


@pytest.mark.parametrize("R", [0, 1])
def test_dose_response_is_the_twin_what_if(R):
    grid, curves = I.dose_response(R)
    truth = D.load()[1]
    scm, fm, seg = D.fitted_twin(R)
    assert set(curves) == set(D.candidates())
    assert grid[0] == -30 and grid[-1] == 30 and 0 in grid
    v, k = "load", grid.index(-10.0)
    exp = twin.what_if(scm, fm, seg[truth["kpi"]], truth["kpi"],
                       {v: twin.to_model_delta(v, -10.0, truth["units"])})["p_fail_after"]
    assert curves[v][k] == pytest.approx(100 * exp)
    assert curves[v][grid.index(0)] == pytest.approx(100 * D.baseline_risk(R))
    assert np.ptp(curves[truth["decoy"]]) < 1e-9          # the decoy does nothing


def test_cause_vs_symptom_separates_decoy_from_causes():
    rows = {r["var"]: r for r in I.cause_vs_symptom(0)}
    truth = D.load()[1]
    dec = rows[truth["decoy"]]
    assert abs(dec["corr"]) > 0.1 and abs(dec["effect_pts"]) < 1e-9 and dec["paths"] == 0
    for v in truth["actionable"]:
        assert abs(rows[v]["effect_pts"]) > 1 and rows[v]["paths"] >= 1


def test_ranked_paths_sorted_and_start_at_exogenous():
    paths = I.ranked_paths(0)
    truth = D.load()[1]
    assert paths and all(p["nodes"][0] in truth["exogenous"] and p["nodes"][-1] == truth["kpi"] for p in paths)
    eff = [abs(p["effect"]) for p in paths]
    assert eff == sorted(eff, reverse=True)


# ------------------------------------------------------------------ pages
def test_status_bar_shows_live_numbers():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "ct-status" in html and f"{100 * D.baseline_risk(0):.1f}% / step" in html
    at.radio(key="regime").set_value(1).run()
    html = " ".join(m.value for m in at.markdown)
    assert "fired at t≈2000" in html and f"{100 * D.baseline_risk(1):.1f}% / step" in html


def test_what_if_reset_buttons_work():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/simulate.py").run()
    assert at.slider(key="wi_load").value == -10.0
    at.slider(key="wi_coolant_flow").set_value(12.0).run()
    next(b for b in at.button if b.label == "Reset to nominal").click().run()
    assert not at.exception
    assert all(at.slider(key=f"wi_{v}").value == 0.0 for v in D.candidates())
    next(b for b in at.button if b.label == "Load −10%").click().run()
    assert at.slider(key="wi_load").value == -10.0


def test_advisor_shows_verification_and_baselines():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/simulate.py").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    for s in ("Recommendation", "Dose-response", "Checked against the simulator",
              "Would a predictive model have advised the same?", "Why it works"):
        assert s in text, s
