"""Unit tests for the Causal Chambers scoring code (no download needed)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin import chambers as cc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_truth_restricted_to_walk_variables_has_26_actuator_edges():
    t = cc.truth_edges(cc.VARIABLES)
    assert len(t) == 26
    assert all(s in cc.ACTUATORS and d in cc.SENSORS for s, d in t)
    assert ("load_in", "rpm_in") in t and ("pot_2", "signal_2") in t
    assert not any(d == "pressure_ambient" for _, d in t)  # its only parent is a fixed setting


def test_truth_drops_constant_variables():
    v = [x for x in cc.VARIABLES if x != "hatch"]
    assert len(cc.truth_edges(v)) == 20


@pytest.mark.skipif(importlib.util.find_spec("causalchamber") is None, reason="package not installed")
def test_truth_matches_published_package():
    from causalchamber.ground_truth import main as gt  # noqa: imports offline module only
    assert set(cc.WT_STANDARD_EDGES) == set(gt._edges_wt_standard)


def test_knowledge_only_is_every_actuator_to_every_sensor():
    k = cc.knowledge_only(cc.VARIABLES)
    assert len(k) == 55
    s = cc.score_graph(k, cc.truth_edges(cc.VARIABLES))
    assert s["recall"] == 1.0 and abs(s["precision"] - 26 / 55) < 1e-12


def test_summary_collapses_lags_and_drops_self_links():
    e = [("a", "b", 1), ("a", "b", 2), ("b", "b", 1), {"source": "c", "target": "a", "lag": 3}]
    assert cc.summary(e) == {("a", "b"), ("c", "a")}


def test_score_graph():
    s = cc.score_graph({("a", "b"), ("b", "c")}, {("a", "b"), ("a", "c")})
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["shd"] == 2
    assert cc.score_graph(set(), {("a", "b")})["f1"] == 0.0


def _experiment(n=60, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.choice([0.01, 1.0], n)
    df = pd.DataFrame({"load_in": a})
    for s in cc.SENSORS:
        df[s] = rng.normal(0, 1, n)
    df["rpm_in"] += 2000 * a
    df["pressure_upwind"] -= 5 * a
    return df


def test_real_effects_sign_size_and_classes():
    r = cc.real_effects(_experiment(), "load_in")
    assert r["low"] == 0.01 and r["high"] == 1.0
    assert abs(r["sensors"]["rpm_in"]["effect"] - 1980) < 5
    assert r["sensors"]["pressure_upwind"]["effect"] < -4
    assert cc.classify(r["sensors"]["rpm_in"]["p"], 132) == "effect"
    assert cc.classify(0.5, 132) == "null"
    assert cc.classify(0.02, 132) == "ambiguous"


def test_corr_slope_and_all_sensor_regression_differ_on_a_mediator():
    # a -> m -> y: the slope of y on a sees the effect; a model that also sees m does not
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 3000)
    m = 2 * a + rng.normal(0, 0.1, 3000)
    y = 3 * m + rng.normal(0, 0.1, 3000)
    df = pd.DataFrame({"a": a, "m": m, "y": y})
    slope, claims = cc.corr_slope(df, "a", "y")
    assert abs(slope - 6) < 0.1 and claims
    coef, claims2 = cc.all_sensor_coef(df, "a", "y")
    assert abs(coef) < 0.2


def test_corr_slope_constant_column():
    df = pd.DataFrame({"a": np.ones(10), "y": np.arange(10.0)})
    assert cc.corr_slope(df, "a", "y") == (0.0, False)


def test_effect_metrics():
    pairs = [
        {"real": 10, "real_class": "effect", "pred": 12, "claims": True},    # right, within 2x
        {"real": -5, "real_class": "effect", "pred": 5, "claims": True},     # wrong sign
        {"real": 3, "real_class": "effect", "pred": 0, "claims": False},     # missed
        {"real": 0.1, "real_class": "null", "pred": 0, "claims": False},     # right null
        {"real": 0.1, "real_class": "null", "pred": 1, "claims": True},      # false effect
        {"real": 1, "real_class": "ambiguous", "pred": 1, "claims": True},   # ignored
    ]
    m = cc.effect_metrics(pairs)
    assert abs(m["I1_sign"] - 1 / 3) < 1e-12
    assert m["I2_null"] == 0.5
    assert m["I4_within_2x"] == 1.0
    assert m["n_effect"] == 3 and m["n_null"] == 2


def test_best_lever():
    real = {"load_in": {"rpm_in": 2000, "mic": 1}, "hatch": {"rpm_in": -100, "mic": 5},
            "_sig": {"load_in": {"rpm_in": True, "mic": False}, "hatch": {"rpm_in": True, "mic": True}}}
    pred = {"load_in": {"rpm_in": 1500, "mic": 9}, "hatch": {"rpm_in": 10, "mic": 1}}
    r = cc.best_lever(real, pred, sensors=["rpm_in", "mic"])
    assert r["n_sensors"] == 2 and r["I3_best_lever"] == 0.5
    assert r["detail"]["mic"] == {"real_best": "hatch", "predicted_best": "load_in"}
    none = cc.best_lever(real, {}, sensors=["rpm_in"])
    assert none["I3_best_lever"] == 0.0  # predicting nothing never counts as a hit


def test_reachable():
    from chambers_eval import reachable
    e = {("a", "b"), ("b", "c"), ("d", "a")}
    assert reachable(e, "a", "c") and not reachable(e, "c", "a") and reachable(e, "d", "c")


def test_saved_result_matches_protocol_if_present():
    p = ROOT / "results" / "chambers.json"
    if not p.exists():
        pytest.skip("not run yet")
    r = json.loads(p.read_text())
    assert r["settings"] == {"tau_max": 3, "alpha": 0.01, "fdr": "none"}
    assert len(r["per_walk"]) == 16 and r["n_effect_pairs"] == 132
    assert "not an industrial plant" in r["data"]
    for m in ["twin_M1", "twin_M2", "lagged_correlation", "granger", "knowledge_only"]:
        assert 0 <= r["graph_summary"][m]["f1"] <= 1
    assert r["graph_summary"]["knowledge_only"]["recall"] == 1.0
