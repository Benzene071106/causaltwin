"""Combined fix, the call-maintenance verdict, refutation checks and the incident report."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltwin import refute, report, simulator, twin  # noqa: E402

TRUTH = simulator.truth_dict()
K, U, ACT = TRUTH["kpi"], TRUTH["units"], TRUTH["actionable"]
NOT_ACT = [v for v in TRUTH["variables"] if v not in ACT]


def _cfg(seed=7, n=2000):
    r = simulator.BASE_EDGES
    return simulator.SimConfig(seed=seed, T=n, regime_change_t=n, regimes=[r, r])


@pytest.fixture(scope="module")
def fitted():
    cfg = _cfg()
    df = simulator.simulate(cfg)
    edges = [(e["source"], e["target"], e["lag"]) for e in TRUTH["regimes"][0]["edges"]]
    scm = twin.fit_scm(df[TRUTH["variables"]], edges)
    fm = twin.fit_failure(df[K], df["failure"])
    return cfg, df, edges, scm, fm


def _sim_cut(cfg, base, moves):
    shift = {v: twin.to_model_delta(v, p, U) for v, p in moves.items()}
    sim = simulator.simulate(cfg, shift=shift)
    p0, p1 = base["fail_prob"].iloc[50:].mean(), sim["fail_prob"].iloc[50:].mean()
    return (p0 - p1) / p0


# ------------------------------------------------------------------ combined fix
def test_combined_fix_needs_smaller_largest_move_than_single(fitted):
    _, df, _, scm, fm = fitted
    rec = twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.5)
    combos = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.5, max_size=3)
    best_single = abs(next(r for r in rec if r["fix"])["fix"]["pct"])
    best_combo = combos[0]
    assert best_combo["fix"] is not None
    assert best_combo["fix"]["pct_each"] < best_single
    assert best_combo["fix"]["rel_reduction"] >= 0.5
    # every lever moves in the direction that lowers the KPI
    for v, p in best_combo["fix"]["moves"].items():
        assert np.sign(p) == -np.sign(twin.total_effect(scm, v, K))
        assert abs(abs(p) - best_combo["fix"]["pct_each"]) < 1e-9


def test_combined_fix_is_minimal(fitted):
    """Slightly less than the reported % must miss the target (bisection is tight)."""
    _, df, _, scm, fm = fitted
    c = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.5, max_size=2)[0]
    f = c["fix"]
    shifts = {v: twin.to_model_delta(v, np.sign(p) * (f["pct_each"] - 0.2), U) for v, p in f["moves"].items()}
    assert twin.what_if(scm, fm, df[K], K, shifts)["rel_reduction"] < 0.5


def test_combined_fix_prediction_matches_simulator(fitted):
    cfg, df, _, scm, fm = fitted
    combos = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.5, max_size=3)
    for c in combos[:3]:
        real = _sim_cut(cfg, df, c["fix"]["moves"])
        assert abs(real - c["fix"]["rel_reduction"]) < 0.06, (c["levers"], real)


def test_combined_fix_ignores_levers_without_effect(fitted):
    _, df, _, scm, fm = fitted
    combos = twin.combined_fix(scm, fm, df[K], K, ACT + [TRUTH["decoy"]], U, 0.5, max_size=2)
    assert all(TRUTH["decoy"] not in c["levers"] for c in combos)


def test_plan_single_with_gentler_alternative(fitted):
    _, df, _, scm, fm = fitted
    rec = twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.5)
    combos = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.5, max_size=3)
    plan = twin.fix_plan(rec, combos, scm, K, NOT_ACT)
    assert plan["kind"] == "single" and plan["gentler"] is not None
    assert "Gentler alternative" in twin.plan_sentence(plan, U, 0.5)


def test_plan_combined_when_no_single_lever_is_enough(fitted):
    _, df, _, scm, fm = fitted
    rec = twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.5, max_pct=6.0)
    combos = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.5, max_pct=6.0, max_size=3)
    assert not any(r["fix"] for r in rec)
    plan = twin.fix_plan(rec, combos, scm, K, NOT_ACT)
    assert plan["kind"] == "combined"
    assert "together" in twin.plan_sentence(plan, U, 0.5)


def test_plan_calls_maintenance_when_nothing_reaches_target(fitted):
    _, df, _, scm, fm = fitted
    rec = twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.95, max_pct=3.0)
    combos = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.95, max_pct=3.0, max_size=3)
    plan = twin.fix_plan(rec, combos, scm, K, NOT_ACT)
    assert plan["kind"] == "maintenance"
    assert 0 < plan["best_reachable"] < 0.95
    assert "ambient_temp" in [d["variable"] for d in plan["drivers"]]
    s = twin.plan_sentence(plan, U, 0.95)
    assert s.startswith("Call maintenance") and "ambient temp" in s


# ------------------------------------------------------------------ refutation
def test_real_causes_survive_refutation(fitted):
    _, df, edges, _, _ = fitted
    for lever in ACT:
        r = refute.refute(df[TRUTH["variables"]], edges, lever, K)
        assert r["verdict"] == "survived", (lever, r["checks"])


def test_placebo_flags_a_fluke_link_from_a_short_window(fitted):
    """A link that is not in the data-generating process (lube pressure -> KPI),
    forced into the graph on a short window, must fail the placebo check."""
    _, df, edges, _, _ = fitted
    bad = [e for e in edges if e[1] != K] + [("lube_pressure", K, 1), ("vibration", K, 1),
                                               ("motor_temp", K, 1)]
    r = refute.refute(df[TRUTH["variables"]].iloc[:300], bad, "lube_pressure", K)
    assert r["verdict"] == "questionable"
    assert not next(c for c in r["checks"] if c["check"] == "placebo_time_shift")["passed"]


def test_refutation_is_deterministic(fitted):
    _, df, edges, _, _ = fitted
    a = refute.refute(df[TRUTH["variables"]], edges, "load", K, seed=3)
    b = refute.refute(df[TRUTH["variables"]], edges, "load", K, seed=3)
    assert a == b


def test_refutation_does_not_mutate_input(fitted):
    _, df, edges, _, _ = fitted
    X = df[TRUTH["variables"]].copy()
    before = X.copy()
    refute.refute(X, edges, "load", K)
    assert X.equals(before) and refute.NOISE not in X.columns


# ------------------------------------------------------------------ report
def _ctx(**over):
    ctx = {"title": "Simulated machine, regime 1", "data_label": "SIMULATED", "period": "t = 0–2000",
           "risk_pct": 18.9, "failures": 334, "steps": 2000, "kpi": K,
           "fix": {"variable": "load", "pct": -10.0, "label": "Reduce load by 10.0%", "p_before": 0.189,
                   "p_after": 0.094, "rel": 0.5, "interval": (0.41, 0.58), "simulated_rel": 0.49},
           "plan_sentence": "Gentler alternative: ...", "causal_paths": ["load → vibration → bearing stress"],
           "decoy": {"variable": "fan_current", "at_max_pct": 30, "rel_at_max": 0.0},
           "refutation": {"verdict": "survived", "passed": 3, "total": 3,
                          "rows": [("Placebo", "falls to 5%", True)]},
           "plant_change": None, "last_failure": None, "generated_at": "2026-12-03 10:00 UTC"}
    ctx.update(over)
    return ctx


def test_report_has_every_section_and_numbers():
    md = report.incident_markdown(_ctx())
    for s in ("# Incident report", "## 1. What is going wrong", "## 2. Why", "## 3. Recommended action",
              "## 4. Refutation checks", "Sign-off", "Reduce load by 10.0%", "18.9% → 9.4%",
              "41–58%", "49%", "Not a cause", "fan current", "SIMULATED", "2026-12-03 10:00 UTC"):
        assert s in md, s
    assert "None" not in md


def test_report_handles_missing_optional_parts():
    md = report.incident_markdown(_ctx(refutation=None, decoy=None, plan_sentence=None,
                                       fix={**_ctx()["fix"], "simulated_rel": None},
                                       plant_change="motor temperature equation stopped fitting"))
    assert "Refutation" not in md and "Not a cause" not in md and "None" not in md
    assert "Plant change detected: motor temperature" in md
