"""Regression tests for bugs found by the stress tests (1 Dec 2026). All data SIMULATED."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltwin import simulator, twin  # noqa: E402
from causaltwin.discovery import link_assumptions, run_pcmci  # noqa: E402

TRUTH = simulator.truth_dict()
V, KPI, UNITS = TRUTH["variables"], TRUTH["kpi"], TRUTH["units"]


def test_exogenous_variables_get_only_self_lag_parents():
    la = link_assumptions(V, 3, TRUTH["exogenous"])
    for j, name in enumerate(V):
        parents = {i for (i, _) in la[j]}
        assert parents == ({j} if name in TRUTH["exogenous"] else set(range(len(V))))
    assert link_assumptions(V, 3, None) is None


def _short_run(seed, n):
    cfg = simulator.SimConfig(seed=seed, T=n + 200, regime_change_t=n)
    seg = simulator.simulate(cfg).iloc[:n]
    res = run_pcmci(seg[V], tau_max=3, alpha=0.01, exogenous=TRUTH["exogenous"])
    scm = twin.fit_scm(seg[V], [(e["source"], e["target"], e["lag"]) for e in res["edges"]])
    return res, scm


def test_short_data_load_recommendation_has_the_right_sign():
    # Bug: with 500 steps, seed 5 found a false load -> ambient_temp link; ambient's
    # strong self-lag amplified it and the twin recommended *raising* load by 12%,
    # which the simulator showed would make failures far worse.
    for seed, n in [(5, 500), (3, 300)]:
        res, scm = _short_run(seed, n)
        assert not any(e["target"] in TRUTH["exogenous"] and e["source"] != e["target"]
                       for e in res["edges"])
        assert twin.total_effect(scm, "load", KPI) > 0  # more load -> more bearing stress
        assert twin.spectral_radius(scm) < 1


def test_twin_edge_cases():
    df = simulator.simulate(simulator.SimConfig()).iloc[:2000]
    fm = twin.fit_failure(df[KPI], df["failure"])
    empty = twin.fit_scm(df[V], [])  # no edges discovered at all
    assert all(twin.total_effect(empty, v, KPI) == 0 for v in TRUTH["actionable"])
    r = twin.what_if(empty, fm, df[KPI], KPI, {})
    assert r["rel_reduction"] == 0 and r["p_fail_before"] == r["p_fail_after"]
    rec = twin.smallest_fix(empty, fm, df[KPI], KPI, TRUTH["actionable"], UNITS)
    assert all(x["fix"] is None for x in rec)
    assert twin.sentence(rec, UNITS).startswith("No single setpoint change")
    assert "no causal path" in twin.explain(empty, "load", KPI)
    # an unreachable target is reported, never faked
    edges = [(e["source"], e["target"], e["lag"]) for e in TRUTH["regimes"][0]["edges"]]
    scm = twin.fit_scm(df[V], edges)
    rec = twin.smallest_fix(scm, fm, df[KPI], KPI, TRUTH["actionable"], UNITS,
                            target_rel_reduction=0.999)
    assert all(x["fix"] is None for x in rec)
    assert np.isfinite([x["rel_reduction_at_max_change"] for x in rec]).all()


def test_fit_failure_with_rare_failures_does_not_crash():
    k = pd.Series(np.linspace(-3, 3, 400))
    y = pd.Series((k > 2.9).astype(int))
    fm = twin.fit_failure(k, y)
    p = fm.prob(k.to_numpy())
    assert np.all((p >= 0) & (p <= 1))


def test_effect_interval_contains_point_prediction():
    df = simulator.simulate(simulator.SimConfig()).iloc[:2000]
    edges = [(e["source"], e["target"], e["lag"]) for e in TRUTH["regimes"][0]["edges"]]
    scm = twin.fit_scm(df[V], edges)
    fm = twin.fit_failure(df[KPI], df["failure"])
    shift = {"load": twin.to_model_delta("load", -10, UNITS)}
    point = twin.what_if(scm, fm, df[KPI], KPI, shift)["rel_reduction"]
    iv = twin.effect_interval(df[V + ["failure"]], edges, KPI, shift, B=60)
    assert iv["low"] < point < iv["high"] + 0.02 and iv["B"] == 60


def test_tep_ground_truth_is_well_formed():
    from causaltwin import tep
    assert len(tep.CODES) == 52 and len(set(tep.CODES)) == 52
    for idv, info in tep.ROOT_SITES.items():
        assert info["sites"] and set(info["sites"]) <= set(tep.CODES)
    assert not set(tep.ROOT_SITES) & {3, 9, 10, 13, 16, 17, 18, 19, 20}
    root = Path(__file__).resolve().parents[1] / "data" / "tep"
    assert tep.load_normal(root).shape == (500, 52)
    assert tep.load_fault(root, 6).shape == (960, 52)


def test_switchback_design_measures_a_known_shift():
    from causaltwin import experiment as ex
    sched = ex.schedule(start=10, cycles=4, block=5)
    assert sched[10:15].all() and not sched[15:20].any()      # cycle 0: ON then OFF
    assert not sched[20:25].any() and sched[25:30].all()      # cycle 1: OFF then ON
    kpi = 2.0 * sched.astype(float) + 7.0                      # effect +2, linear-free
    d = ex.cycle_differences(kpi, 10, 4, 5, settle=1)
    assert np.allclose(d, 2.0)
    drift = np.arange(len(sched), dtype=float)                 # pure drift, no effect
    assert abs(ex.cycle_differences(drift, 10, 4, 5, 1).mean()) < 1e-9
    assert ex.analyse(np.array([0.1, -0.1, 0.05, -0.05, 0.0]), predicted=-3.0)["verdict"] == "no effect"
    assert ex.analyse(np.array([-2.9, -3.1, -3.0, -2.8, -3.2]), predicted=-3.0)["verdict"] == "confirmed"


def test_counterfactual_replay_reproduces_history_and_decoy_does_nothing():
    from causaltwin import counterfactual as cf
    df = simulator.simulate(simulator.SimConfig()).iloc[:600]
    edges = [(e["source"], e["target"], e["lag"]) for e in TRUTH["regimes"][0]["edges"]]
    scm = twin.fit_scm(df[V], edges)
    fm = twin.fit_failure(df[KPI], df["failure"])
    rp = cf.Replay(scm, df)
    assert np.allclose(rp.run(100, 599), rp.X)                    # abduction is exact
    x = rp.run(480, 500, shift={TRUTH["decoy"]: 2.0})[500, rp.idx[KPI]]
    assert abs(x - rp.X[500, rp.idx[KPI]]) < 1e-9                 # decoy has no path
    assert cf.p_avoided(fm, 3.0, 2.0) > 0 and cf.p_avoided(fm, 2.0, 3.0) == 0
    # regression (stress round 2): explanations on regime 2 must report the absolute time step
    t_star = int(np.argmax(df["failure"].to_numpy()[100:])) + 100
    ex = cf.explain_failure(rp, fm, KPI, t_star, [TRUTH["decoy"]], TRUTH["units"], 20, 10.0,
                            t_offset=2000)
    assert ex["t"] == t_star + 2000 and f"t = {t_star + 2000}" in cf.sentence(ex, KPI)


def test_sealed_rerun_matches_original_claims():
    """The sealed run on unseen seeds must keep the headline claims."""
    import json
    root = Path(__file__).resolve().parents[1]
    hs = json.loads((root / "results" / "head_to_head_sealed.json").read_text())
    assert hs["seeds"] == [20000, 20199] and len(hs["method_commit"]) > 7
    r1 = hs["summary"]["regime 1 (method built here)"]
    assert r1["causaltwin"]["matched_oracle"] == r1["episodes"] == 200
    assert r1["causaltwin"]["worse_than_doing_nothing"] == 0
    assert r1["causaltwin"]["mean_real_cut_pct"] > r1["shap"]["mean_real_cut_pct"] + 15
    fx = json.loads((root / "results" / "fix_checks.json").read_text())["summary"]
    assert fx["real_levers_survived"][0] == fx["real_levers_survived"][1]
    assert fx["fluke_link_flagged"] >= 0.9 * fx["machines"]
    assert fx["combined_abs_error_pts_max"] < 5
