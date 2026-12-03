"""Robust (worst-10%) fix, checks on logged data, the nonlinear option and C-MAPSS."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin import cmapss, logcheck, robust, simulator, twin  # noqa: E402
from causaltwin import nonlinear as nl  # noqa: E402

T = simulator.truth_dict()
V, K, U, ACT = T["variables"], T["kpi"], T["units"], T["actionable"]
EDGES = [(e["source"], e["target"], e["lag"]) for e in T["regimes"][0]["edges"]]


def _cfg(seed=7, n=2000, nonlinear=False):
    r = simulator.BASE_EDGES
    return simulator.SimConfig(seed=seed, T=n, regime_change_t=n, regimes=[r, r], nonlinear=nonlinear)


@pytest.fixture(scope="module")
def base():
    df = simulator.simulate(_cfg())
    return df, twin.fit_scm(df[V], EDGES), twin.fit_failure(df[K], df["failure"])


# ------------------------------------------------------------------ robust fix
def test_robust_fix_is_larger_and_safer_than_point_fix(base):
    df, scm, fm = base
    tw = robust.bootstrap_twins(df[V + ["failure"]], EDGES, K, ACT, B=60)
    assert len(tw) == 60
    point = next(r for r in twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.5) if r["fix"])
    rb = next(r for r in robust.robust_fix(tw, ACT, U, 0.5) if r["fix"])
    assert rb["variable"] == point["variable"]
    assert abs(rb["fix"]["pct"]) > abs(point["fix"]["pct"])
    assert rb["fix"]["cvar10"] >= 0.5 and rb["fix"]["cvar10"] <= rb["fix"]["q10"] <= rb["fix"]["mean"]
    cmp_ = robust.compare(tw, [point], [rb], U)
    assert cmp_["point"]["cvar10"] < 0.5 <= cmp_["robust"]["cvar10"]


def test_risk_summary_definitions():
    cuts = np.arange(1, 101) / 100.0
    r = robust.risk_summary(cuts)
    assert r["cvar10"] == pytest.approx(np.mean(cuts[:10]))
    assert r["q10"] == pytest.approx(np.quantile(cuts, 0.1))
    assert r["mean"] == pytest.approx(cuts.mean())


def test_robust_fix_decoy_unreachable(base):
    df, _, _ = base
    tw = robust.bootstrap_twins(df[V + ["failure"]], EDGES, K, [T["decoy"]], B=20)
    assert robust.robust_fix(tw, [T["decoy"]], U, 0.5)[0]["fix"] is None


# ------------------------------------------------------------------ logged data
def _moves(seed, n):
    rng = np.random.default_rng(seed)
    ex = {}
    for v in ACT:
        a, t, lvl = np.zeros(n), 0, 0.0
        while t < n:
            d = int(rng.integers(150, 300))
            lvl = float(rng.choice([-1, 1]) * 1.5) if lvl == 0 or rng.random() < 0.5 else 0.0
            a[t:t + d] = lvl
            t += d
        ex[v] = a
    return ex


def test_find_steps_detects_known_jumps():
    x = pd.Series(np.r_[np.zeros(200), np.ones(200) * 3, np.zeros(200)] + np.random.default_rng(0).normal(0, .3, 600))
    s = logcheck.find_steps(x, 1.5, 100)
    assert len(s) == 2 and abs(s[0] - 200) <= 5 and abs(s[1] - 400) <= 5


def test_logcheck_verifies_with_logged_moves_and_matches_truth():
    df = simulator.simulate(_cfg(seed=31, n=3000), exog=_moves(5, 3000))
    scm, fm = twin.fit_scm(df[V], EDGES), twin.fit_failure(df[K], df["failure"])
    r = logcheck.check_fix(df, scm, fm, K, "load", -10.0, U, ["ambient_temp", "coolant_flow", "spindle_speed"],
                           twin_se=logcheck.twin_effect_se(df[V], EDGES, "load", K))
    assert r["n_events"] >= 8
    assert r["verdict"] == "verified", r["reasons"]
    assert abs(r["log_effect"] / r["twin_effect"] - 1) < 0.3
    assert "Verified on logged data" in logcheck.sentence(r, U)


def test_logcheck_cannot_tell_without_moves_and_sizes_experiment():
    df = simulator.simulate(_cfg(seed=32, n=3000))
    scm, fm = twin.fit_scm(df[V], EDGES), twin.fit_failure(df[K], df["failure"])
    r = logcheck.check_fix(df, scm, fm, K, "load", -10.0, U, ["ambient_temp"])
    assert r["verdict"] == "logs cannot tell"
    assert r["experiment"] and r["experiment"]["steps"] <= 3000
    assert "switchback" in logcheck.sentence(r, U)


def test_logcheck_flags_stale_twin():
    """Twin from regime 1, logs from regime 2: coolant's effect halved."""
    r2 = simulator.regime2_edges()
    after = simulator.simulate(simulator.SimConfig(seed=33, T=3000, regime_change_t=3000, regimes=[r2, r2]),
                               exog=_moves(6, 3000))
    before = simulator.simulate(_cfg(seed=33, n=3000))
    scm = twin.fit_scm(before[V], EDGES)
    fm = twin.fit_failure(after[K], after["failure"])
    r = logcheck.check_fix(after, scm, fm, K, "coolant_flow", 12.0, U,
                           ["ambient_temp", "load", "spindle_speed"],
                           twin_se=logcheck.twin_effect_se(before[V], EDGES, "coolant_flow", K))
    assert r["verdict"] != "verified"


# ------------------------------------------------------------------ nonlinear
def test_nonlinear_option_equals_linear_twin_on_straight_plant(base):
    df, scm, fm = base
    m = nl.fit(df[V], EDGES)
    assert m.bent() == []
    for v, p in (("load", -10.0), ("coolant_flow", 10.0)):
        d = twin.to_model_delta(v, p, U)
        a = nl.what_if_batch(m, fm, df, K, [{v: d}])[0]["rel_reduction"]
        b = twin.what_if(scm, fm, df[K], K, {v: d})["rel_reduction"]
        assert abs(a - b) < 0.01


def test_nonlinear_option_names_bent_equation_and_is_closer_to_simulator():
    cfg = _cfg(seed=11, nonlinear=True)
    df = simulator.simulate(cfg)
    m = nl.fit(df[V], EDGES)
    assert m.bent() == [K]
    assert "bearing stress" in nl.bend_sentence(m)
    scm, fm = twin.fit_scm(df[V], EDGES), twin.fit_failure(df[K], df["failure"])
    p0 = df["fail_prob"].iloc[50:].mean()
    err_l, err_n = [], []
    for v, p in (("load", -20.0), ("coolant_flow", 20.0), ("spindle_speed", -20.0)):
        d = twin.to_model_delta(v, p, U)
        real = (p0 - simulator.simulate(cfg, shift={v: d})["fail_prob"].iloc[50:].mean()) / p0
        err_l.append(abs(twin.what_if(scm, fm, df[K], K, {v: d})["rel_reduction"] - real))
        err_n.append(abs(nl.what_if_batch(m, fm, df, K, [{v: d}])[0]["rel_reduction"] - real))
    assert np.mean(err_n) < np.mean(err_l)


def test_nonlinear_rollout_without_shift_reproduces_data(base):
    df, _, _ = base
    m = nl.fit(df[V], EDGES)
    X = nl.rollout(m, df, [{}])[0]
    assert np.allclose(X, df[V].to_numpy())


def test_nonlinear_smallest_fix_contract(base):
    df, _, fm = base
    m = nl.fit(df[V], EDGES)
    rec = nl.smallest_fix(m, fm, df, K, ACT + [T["decoy"]], U, 0.5)
    assert rec[0]["fix"] and rec[0]["fix"]["rel_reduction"] >= 0.5
    assert next(r for r in rec if r["variable"] == T["decoy"])["fix"] is None


# ------------------------------------------------------------------ C-MAPSS
def test_cmapss_file_matches_published_shape():
    df = cmapss.load(ROOT / "data" / "cmapss" / "train_FD001.txt")
    assert len(df) == 20631 and df.unit.nunique() == 100
    assert df.groupby("unit").cycle.max().between(128, 362).all()
    assert (df.groupby("unit").to_failure.min() == 0).all()


def test_cmapss_first_alarm_needs_k_in_a_row():
    stat = pd.DataFrame({"a": [0, 2, 0, 2, 2, 2, 0], "b": [0] * 7})
    thr = pd.Series({"a": 1.0, "b": 1.0})
    assert cmapss.first_alarm(stat, thr, 3) == (5.0, "a")
    assert np.isinf(cmapss.first_alarm(stat, thr, 4)[0])


# ------------------------------------------------------------------ results files
def test_results_back_the_claims_on_the_beyond_tab():
    rb = json.loads((ROOT / "results" / "robust_eval.json").read_text())["summary"]
    assert rb["robust_fix_reached_target"] == rb["robust_fix_found"] == rb["machines"]
    assert rb["point_fix_reached_target"] < rb["robust_fix_reached_target"]
    lc = json.loads((ROOT / "results" / "logcheck_eval.json").read_text())["summary"]
    assert sum(lc["no_moves"][v]["verified"] for v in lc["levers"]) == 0
    assert lc["stale_twin_flagged_changed_levers"] == lc["stale_twin_changed_lever_checks"]
    ne = json.loads((ROOT / "results" / "nonlinear_eval.json").read_text())["summary"]
    assert ne["nonlinear"]["kpi_equation_declared_bent"] >= 45
    assert ne["nonlinear"]["change_20pct"]["nonlinear_abs_error_pts_mean"] < ne["nonlinear"]["change_20pct"]["linear_abs_error_pts_mean"]
    cm = json.loads((ROOT / "results" / "cmapss.json").read_text())["summary"]
    assert cm["engines"] == 50
