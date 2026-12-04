"""Unit tests for the light-tunnel test code (no download needed)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin import chambers_lt as lt
from causaltwin import twin

ROOT = Path(__file__).resolve().parents[1]


def test_truth_has_39_actuator_edges():
    t = lt.truth_edges()
    assert len(t) == 39
    assert all(a in lt.ACTUATORS and s in lt.SENSORS for a, s in t)
    assert ("pol_1", "angle_1") in t and ("l_32", "vis_3") in t and ("red", "current") in t


@pytest.mark.skipif(importlib.util.find_spec("causalchamber") is None, reason="package not installed")
def test_truth_matches_published_package():
    from causalchamber.ground_truth import main as gt
    assert set(lt.LT_STANDARD_EDGES) == set(gt._edges_lt_standard)


def test_knowledge_only_99():
    k = lt.knowledge_only()
    assert len(k) == 99 and lt.truth_edges() <= k


def test_blocks():
    df = pd.DataFrame({"x": np.arange(20000)})
    b = lt.blocks(df)
    assert len(b) == 10 and all(len(x) == 2000 for x in b) and b[3]["x"].iloc[0] == 6000
    with pytest.raises(ValueError):
        lt.blocks(df.iloc[:100])


def test_intervention_files_keeps_only_our_actuators():
    names = ["uniform_reference", "uniform_red_mid", "uniform_red_strong", "uniform_pol_1_mid",
             "uniform_l_11_mid", "uniform_t_ir_1_mid", "uniform_diode_vis_1_mid", "uniform_osr_c_weak"]
    got = lt.intervention_files(names)
    assert got == [("uniform_l_11_mid", "l_11"), ("uniform_pol_1_mid", "pol_1"),
                   ("uniform_red_mid", "red"), ("uniform_red_strong", "red")]


def test_real_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"red": rng.uniform(0, 85, 5000)})
    exp = pd.DataFrame({"red": rng.uniform(86, 170, 1000)})
    for d in (ref, exp):
        for s in lt.SENSORS:
            d[s] = rng.normal(0, 1, len(d))
        d["ir_1"] += 3 * d["red"]
    r = lt.real_shift(ref, exp, "red")
    assert abs(r["delta"] - 85.5) < 2
    assert abs(r["sensors"]["ir_1"]["effect"] - 3 * r["delta"]) < 1
    assert r["sensors"]["ir_1"]["p"] < 1e-10 and r["sensors"]["vis_3"]["p"] > 1e-4


def test_same_step_corr_graph_orients_actuators():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    df = pd.DataFrame({"red": a, "green": rng.normal(size=2000),
                       "ir_1": a + 0.1 * rng.normal(size=2000), "ir_2": a + 0.1 * rng.normal(size=2000)})
    g = lt.same_step_corr_graph(df)
    assert ("red", "ir_1") in g and ("ir_1", "red") not in g
    assert ("ir_1", "ir_2") in g and ("ir_2", "ir_1") in g  # look-alike sensors, both ways
    assert not any("green" in e for e in g)


def test_pcmciplus_assumptions_are_consistent():
    names = ["red", "pol_1", "ir_1", "angle_1"]
    la = lt.pcmciplus_assumptions(names, 1)
    flip = {"-?>": "<?-", "<?-": "-?>", "o?o": "o?o"}
    for j, d in la.items():
        for (i, tau), v in d.items():
            if tau == 0:
                assert la[i][(j, 0)] == flip[v]
    assert la[0] == {(0, -1): "-?>", (2, 0): "<?-", (3, 0): "<?-"}  # actuator: own past only


def test_graph_to_edges():
    names = ["a", "s", "t"]
    g = np.full((3, 3, 2), "", dtype="<U3")
    g[0, 1, 0], g[1, 0, 0] = "-->", "<--"
    g[1, 2, 0], g[2, 1, 0] = "o-o", "o-o"
    g[0, 0, 1] = "-->"
    r = lt.graph_to_edges(g, names)
    assert set(r["lagged"]) == {("a", "s", 0), ("a", "a", 1)}
    assert r["summary"] == {("a", "s"), ("s", "t"), ("t", "s")} and r["n_unoriented"] == 1


def test_pcmciplus_finds_same_step_link_and_twin_uses_it():
    rng = np.random.default_rng(2)
    n = 1500
    red, pol = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    df = pd.DataFrame({"red": red, "pol_1": pol, "ir_1": 4 * red + 0.1 * rng.normal(size=n),
                       "angle_1": -2 * pol + 0.1 * rng.normal(size=n)})
    r = lt.run_pcmciplus(df)
    assert ("red", "ir_1") in r["summary"] and ("pol_1", "angle_1") in r["summary"]
    scm = twin.fit_scm(df, r["lagged"])
    assert abs(twin.total_effect(scm, "red", "ir_1") - 4) < 0.1
    assert abs(twin.total_effect(scm, "pol_1", "angle_1") + 2) < 0.1


def test_saved_result_if_present():
    p = ROOT / "results" / "chambers_lt.json"
    if not p.exists():
        pytest.skip("not run yet")
    r = json.loads(p.read_text())
    assert r["n_true_edges"] == 39 and r["n_effect_pairs"] == 144 and len(r["per_block"]) == 10
    assert "NOT what the app runs" in r["note"] and "not an industrial plant" in r["data"]
    assert r["graph_summary"]["knowledge_only"]["recall"] == 1.0
