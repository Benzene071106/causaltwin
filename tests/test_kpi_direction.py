"""Low-is-bad KPIs (yield, oil pressure): recommendations must push the KPI UP.
Red-team 4 Dec: with no failure column the twin defined failure as the KPI's top 10%,
so on a 'yield' KPI it recommended the change that lowers yield."""
import numpy as np
import pandas as pd

from causaltwin import pipeline


def plant(seed=0, T=3000):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(T, 3))
    a, b, y = np.full(T, 10.), np.full(T, 10.), np.zeros(T)
    for t in range(1, T):
        a[t] = 10 + .7 * (a[t - 1] - 10) + e[t, 0]
        b[t] = 10 + .7 * (b[t - 1] - 10) + e[t, 1]
        y[t] = .5 * y[t - 1] + 1.5 * (a[t - 1] - 10) + 1.0 * (b[t - 1] - 10) + e[t, 2]
    return pd.DataFrame({"a": a, "b": b, "yield": 80 - y})   # a and b LOWER the yield


def test_low_is_bad_derived_failure_raises_the_kpi():
    df = plant()
    r = pipeline.analyse(df, "yield", ["a", "b"], ["a", "b"], kpi_bad="low")
    best = next(x for x in r["recommendation"] if x["fix"])
    assert best["fix"]["pct"] < 0          # lowering a raises yield, the right way
    assert r["kpi_bad"] == "low" and r["failure_derived"]


def test_high_is_bad_default_is_unchanged_and_points_the_other_way():
    df = plant()
    r = pipeline.analyse(df, "yield", ["a", "b"], ["a", "b"])
    best = next(x for x in r["recommendation"] if x["fix"])
    assert best["fix"]["pct"] > 0 and r["kpi_bad"] == "high"


def test_real_failures_at_low_kpi_give_helpful_combined_moves():
    df = plant()
    p = 1 / (1 + np.exp(-(-3 - (df["yield"] - 80))))     # failures when yield is LOW
    df["failure"] = (np.random.default_rng(9).uniform(size=len(df)) < p).astype(int)
    r = pipeline.analyse(df, "yield", ["a", "b"], ["a", "b"], target_rel_reduction=0.9)
    assert r["kpi_bad"] == "low"
    for c in r["combos"]:
        assert all(m < 0 for m in (c["fix"] or {"moves": {"a": -1}})["moves"].values())
        assert c["rel_reduction_at_max_change"] > 0      # moving both the helpful way helps


def test_bad_direction_value_rejected():
    import pytest
    with pytest.raises(ValueError):
        pipeline.analyse(plant(), "yield", ["a"], kpi_bad="sideways")
