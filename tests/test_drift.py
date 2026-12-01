"""Unit tests for the plant-change alarm (causaltwin/drift.py, scripts/stale_fix.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin import drift, simulator, twin  # noqa: E402

TRUTH = simulator.truth_dict()
V = TRUTH["variables"]
TRUE_EDGES = [(e["source"], e["target"], e["lag"]) for e in TRUTH["regimes"][0]["edges"]]


def _fit(df):
    return twin.fit_scm(df[V], TRUE_EDGES)


def test_residuals_are_standard_on_training_data():
    df = simulator.simulate(simulator.SimConfig(seed=11, T=2000, regime_change_t=10**6))
    z = drift.standardised_residuals(_fit(df), df[V]).dropna()
    assert set(z.columns) == set(V)                    # every variable has an equation here
    ms = (z ** 2).mean()
    assert ms.between(0.9, 1.1).all()
    assert z.mean().abs().max() < 0.1


def test_window_stat_positions_and_values():
    z = pd.DataFrame({"a": np.r_[np.ones(100), 3 * np.ones(100)]})
    st = drift.window_stat(z, window=50, step=25)
    assert list(st.index) == list(range(49, 200, 25))
    assert st.loc[49, "a"] == pytest.approx(1.0) and st.loc[199, "a"] == pytest.approx(9.0)


def test_first_alarm_names_the_breaking_equation():
    st = pd.DataFrame({"x": [1.0, 1.1, 1.2], "y": [1.0, 1.3, 2.5]}, index=[10, 20, 30])
    a = drift.first_alarm(st, 1.25)
    assert a["t"] == 20 and a["equation"] == "y" and a["ranking"][0] == "y"
    assert drift.first_alarm(st, 5.0) is None


def test_mechanism_change_breaks_motor_temp_equation_only():
    """Regime 2 changes the links INTO motor_temp. Its equation must break most;
    bearing_stress still follows its own (unchanged) equation."""
    cfg = simulator.SimConfig(seed=12, T=4000, regime_change_t=2000)
    df = simulator.simulate(cfg)
    scm = _fit(df.iloc[:2000])
    z = drift.standardised_residuals(scm, df[V].iloc[2000:].reset_index(drop=True))
    ms = (z ** 2).mean()
    assert ms.idxmax() == "motor_temp" and ms["motor_temp"] > 1.4
    assert ms["bearing_stress"] < 1.15


def test_kpi_window_stat_is_one_under_no_change():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(5, 2, 5000))
    s = drift.kpi_window_stat(pd.Series(rng.normal(5, 2, 2000)), ref, 200, 50)
    assert s.mean() == pytest.approx(1.0, abs=0.1)


def test_stale_fix_evaluate_end_to_end():
    import stale_fix as sf
    r = sf.evaluate(3000, True, thr=1.45, kthr=3.2)
    assert r["alarm_t"] is not None and r["alarm_t"] >= sf.CHANGE
    assert r["alarm_equation"] == "motor_temp"
    opts = {o["variable"]: o for o in r["old_options"]}
    # the coolant fix goes stale after the change, and the re-learned twin knows it
    assert opts["coolant_flow"]["real_cut_after_change"] < 0.4
    assert opts["coolant_flow"]["new_twin_predicted"] < 0.4 < opts["coolant_flow"]["old_twin_predicted"]
    assert r["new_fix"]["variable"] == "spindle_speed"
    n = sf.evaluate(5000, False, thr=1.45, kthr=3.2)
    assert n["alarm_t"] is None and "old_fix" not in n


def test_cusum_accumulates_small_persistent_excess():
    rng = np.random.default_rng(3)
    z = pd.DataFrame({"a": rng.normal(size=3000), "b": rng.normal(size=3000)})
    z.loc[1500:, "a"] *= np.sqrt(1.3)                 # small variance increase in equation a
    c = drift.cusum(z, k=0.1)
    assert (c >= 0).all().all()
    assert c["a"].iloc[-1] > 100 and c["b"].max() < 60
    assert c["a"].iloc[:1500].max() < 60
