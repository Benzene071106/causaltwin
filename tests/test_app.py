import json
import re
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
PAGES = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "views").glob("*.py"))
SECTIONS = sorted(p.stem for p in (ROOT / "views" / "sections").glob("*.py"))


@pytest.fixture(scope="module")
def at():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_every_page_runs_in_both_regimes(at):
    assert not at.exception
    assert len(PAGES) == 5  # user rule: no more than 5 sidebar tabs
    for regime in (0, 1):
        for p in PAGES:
            at.switch_page(p).run()
            at.radio(key="regime").set_value(regime).run()
            assert not at.exception, (regime, p, [e.message for e in at.exception])


def test_every_page_file_is_in_the_navigation():
    src = (ROOT / "app.py").read_text()
    registered = set(re.findall(r'page\("([a-z_0-9]+\.py)"', src))
    assert registered == {Path(p).name for p in PAGES}


def test_every_section_is_used_by_a_page():
    src = "".join((ROOT / p).read_text() for p in PAGES)
    used = set(re.findall(r'run_section\("([a-z_0-9]+)"\)', src))
    assert used == set(SECTIONS)


def test_main_page_is_problem_why_fix_without_comparisons():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    for h in ("The problem", "Why it is happening", "How to fix it"):
        assert h in text
    assert text.index("The problem") < text.index("Why it is happening") < text.index("How to fix it")
    assert "Do this" in text and ("Don&#x27;t touch" in text or "Don't touch" in text)
    for word in ("SHAP", "Granger", "head-to-head", "Oracle"):
        assert word not in text, word


def test_evidence_reads_results():
    """The headline KPI comes from results/head_to_head_plants.json (200 different plants);
    the one-plant head-to-head table comes from results/head_to_head.json."""
    s = json.loads((ROOT / "results" / "head_to_head.json").read_text())["summary"]
    hp = json.loads((ROOT / "results" / "head_to_head_plants.json").read_text())["summary"]["regime 1"]
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/evidence.py").run()
    assert not at.exception
    vals = [m.value for m in at.metric]
    assert f"{hp['causaltwin']['matched_oracle']} / {hp['episodes']}" in vals
    assert "200 / 200" not in vals  # one-plant noise replicates must not be the headline
    tables = [d.value for d in at.dataframe]
    h2h = next(t for t in tables if "condition" in t.columns)
    assert list(h2h["condition"]) == list(s)
    assert "SHAP" in h2h.columns and "CausalTwin" in h2h.columns


def test_regime_survives_page_switch_and_icon_only_sidebar():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.radio(key="regime").set_value(1).run()
    at.switch_page("views/simulate.py").run()
    assert at.session_state["regime"] == 1
    at.button(key="collapse_sidebar").click().run()
    assert at.session_state["compact"] is True
    assert not at.radio  # workspace hidden in icon-only mode
    at.switch_page("views/causes.py").run()
    assert at.session_state["regime"] == 1 and not at.exception
    at.button(key="expand_sidebar").click().run()
    assert at.session_state["compact"] is False
    assert at.radio(key="regime").value == 1


def test_what_if_empty_state_and_simulator_check():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/simulate.py").run()
    for s in at.slider:
        if s.key and s.key.startswith("wi_"):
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
    from ctui import theme
    # the Streamlit theme and the design tokens must agree, so native widgets match custom components
    assert t["backgroundColor"].upper() == theme.BG.upper()
    assert t["primaryColor"].upper() == theme.ACCENT.upper()
    assert cfg["theme"]["sidebar"]["backgroundColor"].upper() == theme.SIDEBAR.upper()
    assert "Geist" in t["font"] and "Geist Mono" in t["codeFont"]


def test_components_escape_html():
    from ctui import components as C
    out = C._md("<script>x</script> **bold**")
    assert "<script>" not in out and "<b>bold</b>" in out
    assert "&lt;b&gt;" in C.badge("<b>")


def test_your_data_demo_separates_causes_from_look_alikes():
    at = AppTest.from_file(str(ROOT / "views" / "sections" / "your_data.py"), default_timeout=300).run()
    assert not at.exception
    v = {r["variable"]: r["CausalTwin says"] for r in at.dataframe[0].value.to_dict("records")}
    assert v["maintenance (event)"] == "direct cause"
    assert v["fan alarm (event)"].startswith("look-alike")
    assert v["shift change (event)"] == "no link"
    assert v["fan current"].startswith("look-alike")


def test_your_data_upload_mode_waits_for_a_file():
    at = AppTest.from_file(str(ROOT / "views" / "sections" / "your_data.py"), default_timeout=300).run()
    at.radio(key="yd_src").set_value("Upload my own CSV files").run()
    assert not at.exception and not at.dataframe       # empty state, nothing analysed yet


def test_live_monitor_alarms_and_replans_through_the_ui():
    at = AppTest.from_file(str(ROOT / "views" / "sections" / "live.py"), default_timeout=300).run()
    assert not at.exception and at.session_state.lv_mon.status() == "monitoring"
    for _ in range(4):
        at.button(key="lv_jump").click().run()
    m = at.session_state.lv_mon
    assert not at.exception and m.alarm is not None and m.alarm["t"] >= 2000
    assert m.status() == "re-planned" and "spindle speed" in m.plan.sentence
    at.button(key="lv_reset").click().run()
    assert at.session_state.lv_mon.t == 1500 and at.session_state.lv_mon.alarm is None


def test_live_play_stops_refreshing_at_end_of_stream():
    """Play left on after the stream ended used to re-render every 2 s while the tab was open."""
    at = AppTest.from_file(str(ROOT / "views" / "sections" / "live.py"), default_timeout=300).run()
    for _ in range(4):
        at.button(key="lv_jump").click().run()
    at.toggle(key="lv_play").set_value(True).run()
    assert not at.exception
    while not at.session_state.lv_mon.done:
        at.button(key="lv_jump").click().run()
    at.run()
    assert not at.exception and at.session_state.lv_mon.done
    src = (ROOT / "views" / "sections" / "live.py").read_text()
    assert "run_every=2 if _playing else None" in src and "_playing = play and not" in src


def test_diagnosis_offers_refutation_and_incident_report():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert any("refutation checks passed" in e.label for e in at.expander)
    assert [b.key for b in at.get("download_button")] == ["incident_report"]


def test_recommendation_shows_combined_fixes_for_every_target():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/simulate.py").run()
    sl = next(s for s in at.slider if "Target" in s.label)
    for v in (10, 50, 80):
        sl.set_value(v).run()
        assert not at.exception, v
        tables = [d.value for d in at.dataframe]
        combo = next(t for t in tables if "largest single move" in t.columns)
        assert len(combo) == 4  # 3 pairs + all three setpoints


def test_evidence_shows_sealed_rerun_and_fix_checks_from_results():
    hs = json.loads((ROOT / "results" / "head_to_head_sealed.json").read_text())
    fx = json.loads((ROOT / "results" / "fix_checks.json").read_text())["summary"]
    r1 = hs["summary"]["regime 1 (method built here)"]
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/evidence.py").run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert hs["method_commit"][:7] in html
    assert f"{r1['causaltwin']['matched_oracle']}/{r1['episodes']}" in html
    assert f"{fx['fluke_link_flagged']}/{fx['machines']} flukes caught" in html


def test_beyond_tab_renders_numbers_from_results():
    rb = json.loads((ROOT / "results" / "robust_eval.json").read_text())["summary"]
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.switch_page("views/evidence.py").run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Plan for the bad case" in html and "C-MAPSS" in html
    assert f"{rb['robust_fix_reached_target']}/{rb['robust_fix_found']}" in html


def test_server_config_fits_free_plan():
    """Render's free plan has 512 MB. Closed tabs must be released quickly, uploads stay small,
    visitors never see stack traces, and XSRF protection stays on (QA pass 3, 3 Dec)."""
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    s = cfg["server"]
    assert s["disconnectedSessionTTL"] <= 30
    assert s["maxUploadSize"] <= 10
    assert s["enableXsrfProtection"] is True
    assert cfg["client"]["showErrorDetails"] in ("type", "none", False)
    import streamlit.config as stc  # the option name must exist in the pinned Streamlit
    assert stc.get_option("server.disconnectedSessionTTL") is not None


def test_ai4i_tab_does_not_call_rows_machines():
    """AI4I is synthetic: one row is a data point, not a machine (3 Dec review). The stat cards
    said 'Machines 10,000' right under the sentence saying the opposite."""
    at = AppTest.from_file(str(ROOT / "views" / "sections" / "data_ai4i.py"), default_timeout=300).run()
    assert not at.exception
    labels = [m.label for m in at.metric] + [s.label for s in at.selectbox]
    assert labels and not any("achine" in x for x in labels), labels
