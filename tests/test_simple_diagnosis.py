"""5 Dec judge-review fix: a shorter Diagnosis page, method detail behind 'Details' toggles,
larger fix and risk numbers, and no method jargon in operator-facing labels.
Presentation only: these tests also pin that the honest limits stay visible."""
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ctui import components as C
from ctui import data as D
from ctui import theme

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
JARGON = ("PCMCI", "regime", "Regime")


def _visible_markdown(at) -> str:
    """Markdown rendered outside any expander, i.e. what a judge sees without clicking."""
    inside = {id(m) for e in at.main.expander for m in e.markdown}
    return " ".join(m.value for m in at.main.markdown if id(m) not in inside)


def _words(s: str) -> int:
    s = re.sub(r"<(style|script|svg)[^>]*>.*?</\1>|<link[^>]*>", " ", s, flags=re.S)  # prose only
    return len(re.sub(r"<[^>]+>", " ", s).split())


@pytest.fixture(scope="module", params=[0, 1])
def diag(request):
    at = AppTest.from_file(APP, default_timeout=240).run()
    at.radio(key="regime").set_value(request.param).run()
    assert not at.exception
    return request.param, at


def test_operator_labels_have_no_method_jargon():
    for lab in D.REGIME_SHORT + D.REGIME_LABELS:
        assert not any(j in lab for j in JARGON), lab
    src = (ROOT / "app.py").read_text()
    assert 'st.radio("Time period"' in src and '("Period", D.REGIME_SHORT' in src


def test_diagnosis_visible_text_has_no_jargon(diag):
    _, at = diag
    text = _visible_markdown(at)
    for j in JARGON:
        assert j not in text, j


def test_diagnosis_visible_text_is_short(diag):
    """Prose shown before any click, machine graphic excluded: 838 / 871 words (period 1 / 2) before
    this change, 297 / 337 after. Keep it near a third."""
    _, at = diag
    assert _words(_visible_markdown(at)) < 380


def test_method_detail_sits_behind_details_toggles(diag):
    _, at = diag
    labels = [e.label for e in at.expander]
    assert sum(lab.startswith("Details") for lab in labels) >= 4, labels
    det = " ".join(m.value for e in at.expander if e.label.startswith("Details") for m in e.markdown)
    assert "simulated overload event" in det and "conditions" in det


def test_problem_why_fix_order_and_honest_limits_stay_visible(diag):
    R, at = diag
    text = _visible_markdown(at)
    assert text.index("The problem") < text.index("Why it is happening") < text.index("How to fix it")
    # limits stay on the page itself, not only in a toggle
    assert "Checked on logged data" in text and "Structure checks" in text
    assert "not cause them" in text  # the decoy
    assert "verified" not in text.lower()  # never call the twin verified
    if R == 1:
        assert "Plant change detected" in text and "re-planned" in text
        assert "Plant changed:" in text  # stale-fix warning in the machine view


def test_ledger_hides_empty_detail_and_keeps_given_detail(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_html", out.append)
    C.ledger([("good", "A", "", "ok"), ("bad", "B", "why <it> failed", "failed")])
    html = out[0]
    assert html.count("class='d'") == 1 and "why &lt;it&gt; failed" in html


def test_big_number_escapes_and_shows_unit(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_html", out.append)
    C.big_number("Failure risk", "<b>18.9%", "per step", [("Failures", "1 / 2")], theme.BAD)
    assert "&lt;b&gt;18.9%" in out[0] and "per step" in out[0] and "ct-big" in out[0]


def test_callout_without_body_has_no_empty_body(monkeypatch):
    out = []
    monkeypatch.setattr(C, "_html", out.append)
    C.callout("k", "h")
    C.callout("k", "h", "b")
    assert "class='b'" not in out[0] and "class='b'" in out[1]


def test_fix_and_risk_numbers_are_large():
    src = (ROOT / "ctui" / "theme.py").read_text()
    assert ".ct-fix .h {{font-size: 2.15rem;" in src
    assert ".ct-ba .side .n {{font-family: var(--ct-mono); font-size: 2.5rem;" in src
    assert ".ct-big .n {{font-family: var(--ct-mono); font-size: 3.4rem;" in src
