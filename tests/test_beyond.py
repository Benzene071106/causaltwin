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


def test_cmapss_drift_and_pooled_stats():
    s = pd.DataFrame({"a": [1.0] * 4, "b": [-1.0] * 4})
    d = cmapss.drift_stat(s, 2)
    assert np.isnan(d.iloc[0, 0]) and d.iloc[1:].eq(2.0).all().all()      # w * mean^2 = 2 * 1
    ps = cmapss.pooled_stat(s, 2)
    assert ps.columns.tolist() == ["pooled"] and ps["pooled"].iloc[1:].eq(4.0).all()
    pm = cmapss.pooled_stat(s, 2, np.eye(2))
    assert np.allclose(pm["pooled"].iloc[1:], 4.0)                         # identity corr == plain sum
    # strongly correlated columns moving in OPPOSITE directions are surprising -> larger
    corr = np.array([[1.0, 0.9], [0.9, 1.0]])
    assert cmapss.pooled_stat(s, 2, corr)["pooled"].iloc[-1] > 4.0
    with pytest.raises(ValueError):
        cmapss.make_stat(s, "nope", 2)
    for how in cmapss.STATS:
        assert len(cmapss.make_stat(s, how, 2, np.eye(2))) == 4


def test_cmapss_union_takes_earliest_monitor():
    a = pd.DataFrame({"x": [0, 0, 0, 0, 2, 2, 2, 2]})
    b = pd.DataFrame({"y": [0, 2, 2, 2, 0, 0, 0, 0]})
    t = pd.Series({"x": 1.0}), pd.Series({"y": 1.0})
    assert cmapss.first_alarm_union([(a, t[0]), (b, t[1])], 3) == (3.0, "y")
    assert cmapss.first_alarm_union([(a, t[0])], 3) == (6.0, "x")
    assert np.isinf(cmapss.first_alarm_union([(a, t[0] * 5), (b, t[1] * 5)], 3)[0])


def test_cmapss_calibrate_factor_meets_budget():
    quiet = [(pd.DataFrame({"x": [0.5] * 10}), pd.Series({"x": 1.0}))]
    noisy = [(pd.DataFrame({"x": [1.5] * 10}), pd.Series({"x": 1.0}))]
    assert cmapss.calibrate_factor([quiet] * 5, 3, 0) == 1.0
    f = cmapss.calibrate_factor([quiet] * 3 + [noisy] * 3, 3, 1)
    assert 1.5 <= f <= 1.55                                                # just above 1.5
    assert cmapss.calibrate_factor([quiet] * 3 + [noisy] * 3, 3, 3) == 1.0


def test_cmapss_outcome_and_summary():
    assert cmapss.outcome(np.inf, 200) == {"status": "missed", "alarm_cycle": None, "lead": None}
    assert cmapss.outcome(59, 200)["status"] == "false"                    # cycle 60 = 30% of 200
    o = cmapss.outcome(60, 200)
    assert o == {"status": "caught", "alarm_cycle": 61, "lead": 139}
    s = cmapss.summarise([o, cmapss.outcome(np.inf, 200), cmapss.outcome(10, 200), cmapss.outcome(99, 200)])
    assert (s["engines"], s["caught"], s["false"], s["missed"]) == (4, 2, 1, 1)
    assert s["lead_median"] == (139 + 100) / 2


def test_cmapss_selection_rule_order():
    k = cmapss.select_key
    base = {"caught": 40, "false": 5, "lead_median": 100.0}
    assert k({**base, "caught": 41}) > k(base)                             # caught first
    assert k({**base, "false": 4}) > k(base)                               # then fewer false
    assert k({**base, "lead_median": 101.0}) > k(base)                     # then lead
    menu = [("first", base), ("second", dict(base))]
    assert max(menu, key=lambda m: k(m[1]))[0] == "first"                  # exact tie: menu order


def test_cmapss_sealed_files_match_preregistration():
    import hashlib
    reg = (ROOT / "docs" / "cmapss-alarm-preregistration.md").read_text()
    for f in ("train_FD003.txt", "test_FD001.txt", "RUL_FD001.txt"):
        h = hashlib.sha256((ROOT / "data" / "cmapss" / f).read_bytes()).hexdigest()
        assert h in reg, f
    a = cmapss.load(ROOT / "data" / "cmapss" / "train_FD003.txt")
    assert len(a) == 24720 and a.unit.nunique() == 100


def test_cmapss_truncated_life_uses_rul():
    df = cmapss.load_truncated(ROOT / "data" / "cmapss" / "test_FD001.txt", ROOT / "data" / "cmapss" / "RUL_FD001.txt")
    rul = np.loadtxt(ROOT / "data" / "cmapss" / "RUL_FD001.txt")
    assert len(df) == 13096 and df.unit.nunique() == 100
    last = df.groupby("unit").cycle.max()
    assert (df.groupby("unit").life.first() == last + rul).all()
    assert (df.groupby("unit").to_failure.min() == rul).all()


def test_cmapss_commissioned_removes_own_offset():
    zz = pd.DataFrame({"a": np.r_[np.full(30, 5.0), np.full(10, 6.0)]})
    c = cmapss.commissioned(zz, 30)
    assert c["a"].iloc[:30].eq(0).all() and c["a"].iloc[30:].eq(1).all()


def test_cmapss_v2_results_are_reported_honestly():
    v2 = json.loads((ROOT / "results" / "cmapss_v2.json").read_text())
    sel = json.loads((ROOT / "results" / "cmapss_v2_selection.json").read_text())
    tab = sel["table"]
    name = lambda parts: " + ".join(f"{a}:{b}" for a, b in parts)  # noqa: E731
    # the baseline is the best level monitor on validation by the same rule as ours
    raw = [n for n in tab if n.startswith("raw:")]
    assert name(sel["baseline"]) == max(raw, key=lambda n: cmapss.select_key(tab[n]))
    assert v2["selection"]["ours"] == sel["ours"] and v2["selection"]["baseline"] == sel["baseline"]
    # v1 reproduces exactly from the new code (same 41 vs 46 on the old test engines)
    assert (tab["learned:msq"]["caught"], tab["raw:msq"]["caught"]) == (41, 46)
    for r in v2["sealed"].values():
        for sm in r["summary"].values():
            assert sm["caught"] + sm["false"] + sm["missed"] == sm["engines"] == 100
    # the page and README must say we are behind while the numbers say so
    behind = any(r["summary"]["ours"]["caught"] < r["summary"]["baseline"]["caught"] for r in v2["sealed"].values())
    page = (ROOT / "views" / "sections" / "beyond.py").read_text()
    readme = (ROOT / "README.md").read_text()
    if behind:
        assert "still narrowly behind" in page and "still narrowly behind" in readme
    lk = json.loads((ROOT / "results" / "cmapss_v2_links.json").read_text())
    assert lk["links_within_engine_directed"] < lk["links_stacked_engines_directed"]


def test_cmapss_condition_ids_and_normaliser():
    d = pd.DataFrame({"op1": [0.001, 9.998, 42.002, 0.0, 10.0, 42.0],
                      "a": [1.0, 10.0, 100.0, 3.0, 12.0, 104.0], "b": [5.0] * 6})
    assert cmapss.condition(d).tolist() == [0, 10, 42, 0, 10, 42]
    n = cmapss.ConditionNormaliser(d, ["a", "b"])
    assert n.sensors == ["a"]                                              # constant sensor dropped
    z = n(d)
    assert np.allclose(z["a"].groupby(cmapss.condition(d)).mean(), 0)      # each condition centred
    with pytest.raises(ValueError):
        n(pd.DataFrame({"op1": [25.0], "a": [1.0], "b": [5.0]}))           # unseen condition
    g = cmapss.global_normaliser(d, ["a"])(d)
    assert abs(g["a"].mean()) < 1e-12


def test_cmapss_multicondition_results_reported_honestly():
    import hashlib
    reg = (ROOT / "docs" / "cmapss-multicondition-preregistration.md").read_text()
    for f in ("train_FD002.txt", "train_FD004.txt", "test_FD002.txt", "RUL_FD002.txt"):
        assert hashlib.sha256((ROOT / "data" / "cmapss" / f).read_bytes()).hexdigest() in reg, f
    m = json.loads((ROOT / "results" / "cmapss_multi.json").read_text())
    sel = json.loads((ROOT / "results" / "cmapss_multi_selection.json").read_text())
    tab = sel["table"]
    strong = [n for n in tab if n.startswith("strong:")]
    assert " + ".join(f"{a}:{b}" for a, b in sel["strong"]) == max(strong, key=lambda n: cmapss.select_key(tab[n]))
    win = all(r["summary"]["ours"]["caught"] > r["summary"]["strong"]["caught"] for r in m["sealed"].values())
    assert m["verdict_vs_strong"] == ("win" if win else "no win")
    for r in m["sealed"].values():
        for sm in r["summary"].values():
            assert sm["caught"] + sm["false"] + sm["missed"] == sm["engines"]
    if not win:
        assert "no win" in (ROOT / "views" / "sections" / "beyond.py").read_text()
        assert "no win by our own rule" in (ROOT / "README.md").read_text()


def test_random_plant_keeps_structure_and_is_stable():
    p1, p2 = simulator.random_plant(1), simulator.random_plant(2)
    assert set(p1["r1"]) == set(simulator.BASE_EDGES)                     # same structure
    assert p1["r1"] != p2["r1"] and p1 == simulator.random_plant(1)        # differs per seed, reproducible
    for (s, t, lag), c in p1["r1"].items():
        base = simulator.BASE_EDGES[(s, t, lag)]
        assert np.sign(c) == np.sign(base)
        if s != t:
            assert 0.5 * abs(base) <= abs(c) <= 1.5 * abs(base)
    assert p1["r2"][("coolant_flow", "motor_temp", 1)] == 0.5 * p1["r1"][("coolant_flow", "motor_temp", 1)]
    assert 0.2 <= p1["r2"][("spindle_speed", "motor_temp", 1)] <= 0.6
    assert simulator._spectral_radius(p1["r1"]) < 0.99 and simulator._spectral_radius(p1["r2"]) < 0.99
    assert p1["fail_scale"] > 0


def test_review_reruns_reported_honestly():
    hp = json.loads((ROOT / "results" / "head_to_head_plants.json").read_text())["summary"]
    r1 = hp["regime 1"]
    assert len(r1["best_lever_varies_across_plants"]) > 1                  # really different plants
    readme = (ROOT / "README.md").read_text()
    assert f"{r1['causaltwin']['matched_oracle']} / 200" in readme
    ab = json.loads((ROOT / "results" / "alarm_baselines.json").read_text())["results"]
    full, half = ab["full-size change (stale_fix seeds)"], ab["half-size change (stress round 3 seeds)"]
    assert f"caught {full['levels_window']['caught']}" in readme
    assert f"**{half['twin_cusum']['caught']} / 100** half-size" in readme
    assert "caught **69" not in readme and "in progress" not in readme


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
