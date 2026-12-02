"""Unit tests for live mode (causaltwin/live.py)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin import live, simulator  # noqa: E402

TRUTH = simulator.truth_dict()
V, KPI = TRUTH["variables"], TRUTH["kpi"]
LEVERS = TRUTH["actionable"] + [TRUTH["decoy"]]
THR = json.loads((ROOT / "results" / "stale_fix.json").read_text())["summary"]["threshold_twin"]


def _mon(df):
    return live.LiveMonitor(df, V, KPI, LEVERS, TRUTH["units"], TRUTH["exogenous"], THR)


@pytest.fixture(scope="module")
def changing():
    return pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")   # changes at t = 2000


def test_starts_after_training_with_a_plan(changing):
    m = _mon(changing)
    assert m.t == 1500 and m.status() == "monitoring" and m.alarm is None
    assert m.plan.rec[0]["variable"] == "load" and "Reducing load" in m.plan.sentence
    assert 0 < m.risk() < 1


def test_alarm_after_change_then_replan(changing):
    m = _mon(changing)
    m.advance(450)                                    # up to t = 1950, before the change
    assert m.alarm is None
    while m.alarm is None and not m.done:
        m.advance(25)
    assert m.alarm["t"] >= 2000 and m.alarm["equation"] == "motor_temp"
    assert m.status().startswith("re-learning")
    while len(m.plans) == 1 and not m.done:
        m.advance(100)
    assert m.status() == "re-planned"
    assert m.plans[1].t_learned[0] == m.alarm["t"] + 1
    assert m.plan.rec[0]["variable"] == "spindle_speed"   # the best lever switches after the change
    rep = [x for x in m.log if x["kind"] == "replanned"][0]
    assert ("spindle_speed", "motor_temp") in rep["links_gained"]


def test_no_alarm_on_a_machine_that_does_not_change():
    df = simulator.simulate(simulator.SimConfig(seed=5001, T=3500, regime_change_t=10**6))
    m = _mon(df)
    m.advance(5000)
    assert m.done and m.t == len(df) and m.alarm is None and len(m.plans) == 1


def test_advance_is_cumulative_and_clamped(changing):
    m = _mon(changing)
    m.advance(100); m.advance(100)
    assert m.t == 1700
    m.advance(10**6)
    assert m.t == len(changing) and m.done


def test_fresh_copies_are_independent_and_match_a_new_monitor(changing):
    base = _mon(changing)
    a, b = base.fresh(), base.fresh()
    for _ in range(16):                               # past the change: alarm + re-plan
        a.advance(100)
    assert a.alarm is not None and len(a.plans) == 2
    assert b.t == 1500 and b.alarm is None and len(b.plans) == 1 and len(b.log) == 1
    assert base.t == 1500 and base.alarm is None and len(base.plans) == 1 and len(base.log) == 1
    ref = _mon(changing)
    for _ in range(16):
        ref.advance(100)
    assert [e["text"] for e in a.log] == [e["text"] for e in ref.log]
