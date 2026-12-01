"""Unit tests for the head-to-head evaluation (scripts/head_to_head.py) and the
baselines it uses. They check the harness grades methods correctly, not just that
it runs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin import simulator  # noqa: E402
from causaltwin.baselines import lagged_slope  # noqa: E402

shap_missing = False
try:
    import shap  # noqa: F401
    import xgboost  # noqa: F401
except ImportError:
    shap_missing = True

h = pytest.importorskip("head_to_head") if not shap_missing else None
needs_shap = pytest.mark.skipif(shap_missing, reason="offline deps (xgboost, shap) not installed")


def test_lagged_slope_sign():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = np.r_[0.0, -2.0 * x[:-1]] + 0.1 * rng.normal(size=500)
    df = pd.DataFrame({"x": x, "y": y})
    assert lagged_slope(df, "x", "y") == pytest.approx(-2.0, abs=0.05)


@needs_shap
def test_shap_ranks_a_real_driver_first_and_gets_its_direction():
    from causaltwin.baselines import shap_lever_ranking
    rng = np.random.default_rng(1)
    T = 3000
    a = rng.normal(size=T)            # raises risk
    b = rng.normal(size=T)            # lowers risk
    c = rng.normal(size=T)            # irrelevant
    risk = np.r_[0.0, 2.0 * a[:-1] - 1.0 * b[:-1]]
    fail = (rng.random(T) < 1 / (1 + np.exp(-(risk - 1)))).astype(int)
    df = pd.DataFrame({"a": a, "b": b, "c": c, "failure": fail})
    r = shap_lever_ranking(df, ["a", "b", "c"], ["a", "b", "c"], seed=0)
    by = {x["lever"]: x for x in r}
    assert r[0]["lever"] == "a"
    assert by["a"]["direction"] == 1 and by["b"]["direction"] == -1
    assert by["c"]["mean_abs_shap"] < by["b"]["mean_abs_shap"]


@needs_shap
def test_regime_config_is_pure():
    """Held-out episodes must be generated from regime 2 only, regime-1 ones from regime 1."""
    c1, c2 = h.make_cfg(5, 1), h.make_cfg(5, 2)
    assert c1.regimes[0] == c1.regimes[1] == simulator.BASE_EDGES
    assert c2.regimes[0] == c2.regimes[1] == simulator.regime2_edges()
    assert c1.T == h.N


@needs_shap
def test_decoy_change_has_zero_real_effect():
    cfg = h.make_cfg(1000, 1)
    df = simulator.simulate(cfg)
    assert h.real_cut(cfg, df, "fan_current", -1) == pytest.approx(0.0, abs=1e-12)
    # and a real lever in the right direction helps
    assert h.real_cut(cfg, df, "load", -1) > 0.2


@pytest.fixture(scope="module")
def ep():
    if shap_missing:
        pytest.skip("offline deps not installed")
    return h.episode(1000, 1)


@needs_shap
def test_episode_scores_each_pick_with_the_simulator(ep):
    cfg = h.make_cfg(1000, 1)
    df = simulator.simulate(cfg)
    for m in ("correlation", "granger", "shap", "causaltwin", "oracle"):
        p = ep[m]
        assert p["lever"] in h.CANDS and p["direction"] in (-1, 1)
        assert p["real_cut"] == pytest.approx(h.real_cut(cfg, df, p["lever"], p["direction"]))


@needs_shap
def test_oracle_is_an_upper_bound_and_random_is_the_average(ep):
    for m in ("correlation", "granger", "shap", "causaltwin"):
        assert ep[m]["real_cut"] <= ep["oracle"]["real_cut"] + 1e-12
    assert ep["random"]["real_cut"] < ep["oracle"]["real_cut"]


@needs_shap
def test_correlation_baseline_falls_for_decoy_and_twin_does_not(ep):
    assert ep["correlation"]["lever"] == "fan_current"
    assert ep["causaltwin"]["lever"] != "fan_current"
    assert "fan_current" not in ep["causaltwin_kpi_parents"]


def test_summarise_counts_and_stats():
    import importlib
    if shap_missing:
        pytest.skip("offline deps not installed")
    hh = importlib.import_module("head_to_head")

    def fake(i, ct, other):
        e = {"causaltwin_predicted_cut": ct, "causaltwin_kpi_parents": ["vibration"]}
        for m in hh.METHODS:
            e[m] = {"lever": "load", "direction": -1, "real_cut": other}
        e["causaltwin"] = {"lever": "load", "direction": -1, "real_cut": ct}
        e["oracle"] = {"lever": "load", "direction": -1, "real_cut": max(ct, other)}
        e["correlation"] = {"lever": "fan_current", "direction": -1, "real_cut": 0.0}
        return e

    eps = [fake(i, 0.5, 0.3) for i in range(12)]
    s = hh.summarise(eps)
    assert s["correlation"]["picked_decoy"] == 12
    assert s["correlation"]["causaltwin_better_worse_tied"] == [12, 0, 0]
    assert s["granger"]["causaltwin_minus_this_mean_pts"] == pytest.approx(20.0)
    assert s["causaltwin"]["matched_oracle"] == 12
    assert s["causaltwin_prediction_abs_error_pts_mean"] == 0.0
    assert s["correlation"]["sign_test_p"] < 0.001


@needs_shap
def test_hidden_confounder_is_really_hidden(monkeypatch):
    """With ambient_temp hidden, no method may see it (PCMCI, correlation, SHAP inputs)."""
    seen_cols = []
    real = h.run_pcmci

    def spy(X, **kw):
        seen_cols.append(list(X.columns))
        assert "ambient_temp" not in kw.get("exogenous", [])
        return real(X, **kw)

    monkeypatch.setattr(h, "run_pcmci", spy)
    e = h.episode(1001, 1, ("ambient_temp",))
    assert seen_cols and "ambient_temp" not in seen_cols[0]
    assert e["hidden"] == ["ambient_temp"]
    assert "ambient_temp" not in e["causaltwin_kpi_parents"]
