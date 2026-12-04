"""Unit tests for causaltwin/assumptions.py on small plants with a known answer."""
import numpy as np
import pandas as pd
import pytest

from causaltwin import assumptions as A
from causaltwin import twin


def plant(kind="open", T=3000, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(T, 3))
    a, b, y = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(1, T):
        if kind == "loop":
            a[t] = -0.6 * y[t - 1] + 0.5 * e[t, 0]
        else:
            a[t] = 0.7 * a[t - 1] + e[t, 0]
        b[t] = 0.7 * b[t - 1] + e[t, 1]
        drive = 1.5 * a[t] if kind == "same" else (0.6 * a[t - 1] ** 2 if kind == "curve" else 1.5 * a[t - 1])
        y[t] = 0.5 * y[t - 1] + drive + e[t, 2]
    return pd.DataFrame({"a": a + 10, "b": b + 10, "y": y + 50})


EDGES = [("a", "a", 1), ("b", "b", 1), ("y", "y", 1), ("a", "y", 1)]


def test_feedback_found_only_in_closed_loop():
    assert not A.feedback_check(plant("open"), "a", ["a", "b"], edges=EDGES)["feedback"]
    fb = A.feedback_check(plant("loop"), "a", ["a", "b"], edges=EDGES)
    assert fb["feedback"] and ("y", "a", 1) in fb["links"]


def test_feedback_ignores_variables_the_lever_does_not_reach():
    # b is not reached by a, so even if it predicted a it would not count as feedback
    fb = A.feedback_check(plant("open"), "a", ["a", "b"], edges=[("a", "y", 1)])
    assert fb["feedback"] is False


def test_closed_loop_effect_matches_theory():
    df = plant("loop")
    scm = twin.fit_scm(df, [("y", "y", 1), ("a", "y", 1), ("y", "a", 1)])
    # a = -0.6 y(-1); y = 0.5 y(-1) + 1.5 a(-1): dy/d(target) = 1.5 / (0.5 + 0.9)
    assert A.closed_loop_effect(scm, "a", "y") == pytest.approx(1.5 / 1.4, rel=0.05)


def test_closed_loop_effect_equals_total_effect_without_feedback():
    df = plant("open")
    scm = twin.fit_scm(df, EDGES)
    assert A.closed_loop_effect(scm, "a", "y") == pytest.approx(twin.total_effect(scm, "a", "y"), rel=1e-6)


def test_curvature_detects_bend_and_vertex():
    c = A.curvature_check(plant("curve"), "a", "y")
    assert c["curved"] and c["convex"] and abs(c["vertex"] - 10) < 0.3
    assert not A.curvature_check(plant("open"), "a", "y")["curved"]


def test_observed_range_cap_and_vertex():
    s = pd.Series(np.random.default_rng(1).normal(100, 5, 5000))
    down, up = A.observed_range_cap(s, nominal=100.0)
    assert 7 < down < 10 and 7 < up < 10           # 1.645 sd = 8.2% of 100
    down_v, _ = A.observed_range_cap(s, nominal=100.0, vertex=97.0)
    assert down_v == pytest.approx(100 * (s.mean() - 97) / 100, abs=0.05)


def test_same_step_flagged_only_when_present():
    df = plant("same")
    scm = twin.fit_scm(df, [("a", "a", 1), ("y", "y", 1)])
    assert A.same_step_check(df, scm, [("a", "a", 1), ("y", "y", 1)], "a", "y")["same_step"]
    df = plant("open")
    scm = twin.fit_scm(df, EDGES)
    assert not A.same_step_check(df, scm, EDGES, "a", "y")["same_step"]


def test_robustness_value_bounds_and_order():
    df = plant("open")
    strong = A.robustness_value(df, EDGES, "a", "y")
    assert 0 < strong < 1
    weak = plant("open").assign(y=lambda d: d.y + np.random.default_rng(3).normal(0, 20, len(d)))
    assert A.robustness_value(weak, EDGES, "a", "y") < strong
    assert A.robustness_value(df, EDGES, "b", "y") is None


def test_check_all_and_messages():
    c = A.check_all(plant("loop"), EDGES, "y", ["a", "b"], ["a", "b"])
    assert not c["structure_ok"] and c["flags"]["a"] == ["feedback"] and c["flags"]["b"] == []
    msgs = A.messages(c, "y", {"a": (3.0, 1.07)})
    assert any(m["check"] == "feedback" and "+1.07" in m["text"] for m in msgs)


def _twin(df, edges):
    scm = twin.fit_scm(df, edges)
    fm = twin.fit_failure(df["y"], (df["y"] > df["y"].quantile(0.8)).astype(int))
    units = {v: {"nominal": abs(df[v].mean()), "scale": 1.0, "unit": ""} for v in df.columns}
    return scm, fm, units


def test_smallest_fix_respects_caps_and_defaults_unchanged():
    df = plant("open")
    scm, fm, units = _twin(df, EDGES)
    free = twin.smallest_fix(scm, fm, df["y"], "y", ["a"], units)
    assert free == twin.smallest_fix(scm, fm, df["y"], "y", ["a"], units, caps=None)
    need = abs(free[0]["fix"]["pct"])
    capped = twin.smallest_fix(scm, fm, df["y"], "y", ["a"], units, caps={"a": (need - 1, need - 1)})
    assert capped[0]["fix"] is None and capped[0]["max_pct"] == need - 1


def test_combined_fix_respects_tightest_cap():
    df = plant("open")
    scm, fm, units = _twin(df, EDGES + [("b", "y", 1)])
    combos = twin.combined_fix(scm, fm, df["y"], "y", ["a", "b"], units, caps={"a": (0.5, 0.5)})
    assert all(c["max_pct"] <= 0.5 for c in combos)


def test_fix_plan_cannot_tell_when_fix_lever_moves_same_step():
    df = plant("open")
    scm, fm, units = _twin(df, EDGES)
    rec = twin.smallest_fix(scm, fm, df["y"], "y", ["a", "b"], units)
    assert twin.fix_plan(rec, [], scm, "y", [])["kind"] == "single"
    plan = twin.fix_plan(rec, [], scm, "y", [], same_step=["a"])
    assert plan["kind"] == "cannot_tell" and plan["estimate"]["variable"] == "a"
    assert "unconfirmed" in twin.plan_sentence(plan, units, 0.5)
    none = twin.fix_plan([dict(r, fix=None) for r in rec], [], scm, "y", [], same_step=["b"])
    assert none["kind"] == "cannot_tell" and none["estimate"] is None


def test_curved_model_recovers_bend():
    cm = A.curved_model(plant("curve"), "a", "y")
    assert cm["B2"] > 0.3 and abs(cm["B1"]) < 0.3          # y = 0.6 a(-1)^2 around a = 10
    d = A.curved_kpi_shift(cm, 1.0)
    assert d.mean() > 0 and np.isclose(A.curved_kpi_shift(cm, 0.0), 0).all()
