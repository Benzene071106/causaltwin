"""Unit tests for the decision-focused experiment loop (experiment.posterior_effect,
experiment.next_lever) and scripts/experiment_curve.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin import experiment as ex  # noqa: E402


def test_posterior_is_precision_weighted():
    rng = np.random.default_rng(0)
    delta = 2.0
    d = 3.0 * delta + rng.normal(0, 0.5, size=400)       # true effect 3.0 per unit
    p = ex.posterior_effect(prior_mean=1.0, prior_sd=1.0, diffs=d, delta=delta)
    assert p["measured"] == pytest.approx(3.0, abs=0.05)
    assert 1.0 < p["mean"] <= p["measured"] + 1e-9        # pulled toward data
    assert p["mean"] == pytest.approx(3.0, abs=0.05)       # data dominate when precise
    assert p["sd"] < p["measured_se"] + 1e-12 and p["sd"] < 1.0


def test_posterior_keeps_prior_without_data_and_with_weak_data():
    p = ex.posterior_effect(2.0, 0.5, np.array([1.0, 2.0]), 1.0)
    assert p == {"mean": 2.0, "sd": 0.5, "n_cycles": 2}
    rng = np.random.default_rng(1)
    weak = ex.posterior_effect(2.0, 0.1, rng.normal(10, 50, size=5), 1.0)
    assert abs(weak["mean"] - 2.0) < 0.5                   # a noisy test barely moves a firm prior


def test_posterior_sign_follows_delta_direction():
    d = np.full(10, -4.0) + np.linspace(-0.1, 0.1, 10)     # KPI fell by 4 for delta = -2
    p = ex.posterior_effect(0.0, 100.0, d, delta=-2.0)
    assert p["measured"] == pytest.approx(2.0, abs=1e-6)


def _rec(*vs):
    return [{"variable": v, "fix": {"pct": -5} if ok else None,
             "rel_reduction_at_max_change": 0.6 if ok else 0.0} for v, ok in vs]


def test_next_lever_targets_the_recommended_lever_until_precise():
    post = {"load": {"mean": 1.0, "sd": 0.5}, "coolant_flow": {"mean": -1.0, "sd": 0.5},
            "fan_current": {"mean": 0.8, "sd": 0.4}}
    rec = _rec(("load", True), ("coolant_flow", True), ("fan_current", False))
    assert ex.next_lever(rec, post) == "load"
    post["load"]["sd"] = 0.05
    assert ex.next_lever(rec, post) == "coolant_flow"      # runner-up next
    post["coolant_flow"]["sd"] = 0.01
    assert ex.next_lever(rec, post) is None                 # fan has no fix: never chosen


@pytest.fixture(scope="module")
def mach():
    import experiment_curve as ec
    return ec, ec.machine(2000)


def test_curve_starts_equal_and_no_experiments_is_flat(mach):
    ec, m = mach
    first = {p: m["policies"][p]["curve"][0]["real_cut"] for p in ec.POLICIES}
    assert len(set(round(x, 12) for x in first.values())) == 1   # same start for all
    ne = m["policies"]["no experiments"]
    assert len({round(c["real_cut"], 12) for c in ne["curve"]}) == 1 and ne["tested"] == []
    for p in ec.POLICIES:
        assert len(m["policies"][p]["curve"]) == ec.ROUNDS + 1


def test_curve_real_cut_is_measured_in_simulator(mach):
    ec, m = mach
    from causaltwin import simulator
    cfg = simulator.SimConfig(seed=2000, T=ec.N, regime_change_t=10**6)
    base = simulator.simulate(cfg)
    c = m["policies"]["decision-focused"]["curve"][-1]
    assert c["real_cut"] == pytest.approx(ec.real_cut(cfg, base, c["lever"], c["pct"]))


def test_round_robin_cycles_levers(mach):
    ec, m = mach
    assert m["policies"]["round-robin"]["tested"][:4] == ec.CANDS


def test_next_lever_when_no_lever_reaches_the_target():
    """Regression (stress round 3, prior 100%, seed 2048): no fix within range crashed the loop."""
    post = {"load": {"mean": 0.3, "sd": 0.3}, "coolant_flow": {"mean": -0.2, "sd": 0.2},
            "fan_current": {"mean": 0.0, "sd": 0.1}}
    rec = [{"variable": "load", "fix": None, "rel_reduction_at_max_change": 0.30},
           {"variable": "coolant_flow", "fix": None, "rel_reduction_at_max_change": 0.40},
           {"variable": "fan_current", "fix": None, "rel_reduction_at_max_change": 0.0}]
    assert ex.next_lever(rec, post) == "coolant_flow"
    post["coolant_flow"]["sd"] = 0.001
    assert ex.next_lever(rec, post) == "load"
    post["load"]["sd"] = 0.001
    assert ex.next_lever(rec, post) is None          # the useless lever is never tested


def test_machine_survives_a_wide_prior():
    import experiment_curve as ec
    m = ec.machine(2048, 1.0)
    for p in ec.POLICIES:
        assert len(m["policies"][p]["curve"]) == ec.ROUNDS + 1
