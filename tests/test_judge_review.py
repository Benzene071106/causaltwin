"""Regression tests for the mock-judge review of 3 Dec 2026: numbers that must agree across pages,
what-if outcomes shown with the right tone, honest Twin Analyst fallbacks. All data SIMULATED."""
import json
import time
from pathlib import Path

import pytest

from ctui import assistant as A
from ctui import data as D
from ctui import insight as I
from ctui import plant as P

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


# ---------------------------------------------------------------- one number, one value
def test_machine_view_shows_the_same_reading_as_the_failure_list():
    """Judge: failure at t=1947 listed with bearing stress 55.9, machine view showed 32.0
    (a 10-step mean). The machine view now shows the reading at the step."""
    _, truth, *_ = D.load()
    _, _, seg = D.fitted_twin(0)
    pos = int(seg.index[seg["failure"] == 1][-1]) - truth["regimes"][0]["t_start"]
    kpi = truth["kpi"]
    st_ = P.state_at(seg, truth["units"], truth["variables"], pos)
    assert st_[kpi]["value"] == pytest.approx(float(I.physical(kpi, seg[kpi].iloc[pos])))


def test_status_bar_failure_count_matches_regime_and_counterfactual_subset_is_explained():
    df, truth, *_ = D.load()
    for r, reg in enumerate(truth["regimes"]):
        assert D.n_failures(r) == int(df["failure"].iloc[reg["t_start"]:reg["t_end"]].sum())
    cf = json.loads((ROOT / "results" / "counterfactual.json").read_text())["summary"]["load"]
    seg = df.iloc[truth["regimes"][0]["t_start"]:truth["regimes"][0]["t_end"]]
    # the counterfactual check skips the first 100 steps (replay history), which is why it is smaller
    assert cf["failures"] == int(seg["failure"].iloc[100:].sum()) < D.n_failures(0)
    for f in ("views/sections/explain.py", "views/sections/benchmark.py"):
        assert "D.n_failures(0)" in (ROOT / f).read_text()


def test_twin_error_in_status_bar_is_per_regime_like_the_simulate_page():
    rec = D.load()[4]
    for r in (0, 1):
        chk = rec["regimes"][r]["simulator_check"]
        want = 100 * max(abs(c["predicted_rel_reduction"] - c["simulated_rel_reduction"]) for c in chk)
        assert D.sim_check(r)["err_pts"] == pytest.approx(want)
    assert "D.sim_check(R)['err_pts']" in (ROOT / "app.py").read_text()


def test_verified_count_leaves_out_the_no_effect_decoy():
    for r in (0, 1):
        sc = D.sim_check(r)
        assert all(c["variable"] != "fan_current" for c in sc["real"])
        assert [c["variable"] for c in sc["null"]] == ["fan_current"]
        assert sc["n"] == len(sc["all"]) - 1 and sc["inside"] <= sc["n"]


# ---------------------------------------------------------------- what-if outcome tone
def test_worse_outcome_is_shown_as_bad_not_success():
    msg, tone = I.what_if_verdict(0.178, 0.899, 0.189, 0.894)  # the judge's load +30%, coolant -30%
    assert tone == "bad" and "Risk rises" in msg and "+405% risk" in msg
    msg, tone = I.what_if_verdict(0.189, 0.094, 0.189, 0.094)
    assert tone == "good" and "-50% risk" in msg
    assert I.what_if_verdict(0.189, 0.1891, 0.189, 0.189)[1] == "flat"
    assert I.risk_change_label(0.2, 0.3) == "+50% risk" and I.risk_change_label(0.2, 0.1) == "-50% risk"


def test_no_success_box_hard_coded_in_what_if():
    src = (ROOT / "views/sections/what_if.py").read_text()
    assert "st.success(f\"Simulator" not in src and "what_if_verdict" in src


# ---------------------------------------------------------------- failure wording
def test_no_claim_that_the_machine_stops():
    for f in list((ROOT / "views").rglob("*.py")) + list((ROOT / "ctui").glob("*.py")) + [ROOT / "app.py"]:
        assert "has to stop" not in f.read_text(), f
    assert "simulated overload event" in (ROOT / "views/diagnosis.py").read_text()


# ---------------------------------------------------------------- Twin Analyst
def test_every_suggested_question_is_understood_by_the_template():
    for q in A.SUGGESTIONS:
        assert A.understood(q), q
        a = A.template_answer(q, 0, note=A.PRESET_NOTE)
        assert a.on_topic and a.mode == "template" and a.unverified == []


def test_unmatched_question_says_so_and_is_not_marked_on_topic():
    a = A.template_answer("What colour is the operator's car?", 0)
    assert not a.on_topic and a.text.startswith("I could not match that question")
    assert a.to_dict()["on_topic"] is False


def test_answer_budget_is_15_seconds_total():
    assert A.API_TIMEOUT_S == 15.0
    with pytest.raises(TimeoutError):
        A._remaining(time.monotonic() + 1.0)
    assert A._remaining(time.monotonic() + 10) > 9


def test_gemini_does_not_try_fallback_model_when_budget_is_spent(monkeypatch):
    calls = []

    class Slow:
        class models:
            @staticmethod
            def generate_content(model, contents, config):
                calls.append((model, config.http_options.timeout))
                raise TimeoutError("slow")

    monkeypatch.setattr(A, "API_TIMEOUT_S", 3.0)
    t = [0.0]
    monkeypatch.setattr(A.time, "monotonic", lambda: t[0])

    def gen(model, contents, config):
        calls.append((model, config.http_options.timeout))
        t[0] += 2.5  # the first model eats most of the budget
        raise TimeoutError("slow")
    Slow.models.generate_content = staticmethod(gen)
    with pytest.raises(TimeoutError):
        A.gemini_answer("Status?", 0, client=Slow(), models=["m1", "m2"])
    assert [c[0] for c in calls] == ["m1"] and calls[0][1] <= 3000


def test_ui_presets_bypass_the_model():
    src = (ROOT / "ctui/assistant_ui.py").read_text()
    assert "A.template_answer(q, regime, note=A.PRESET_NOTE) if preset" in src
    assert "may not answer your question" in src
