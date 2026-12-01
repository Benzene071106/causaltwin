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
