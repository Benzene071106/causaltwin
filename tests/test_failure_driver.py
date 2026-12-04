"""Failures that follow a sensor other than the chosen KPI must be pointed out.
Red-team 4 Dec: failures driven by vibration, KPI = temperature -> 'Call maintenance'
on 5/5 plants; the lever that drives vibration was never named."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from causaltwin import assumptions, pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "redteam"))
warnings.filterwarnings("ignore")
breaks = pytest.importorskip("breaks")


def test_auc_basics():
    y = np.r_[np.zeros(50), np.ones(50)]
    assert assumptions.auc(np.arange(100), y) == 1.0
    assert assumptions.auc(-np.arange(100), y) == 1.0            # direction-free
    assert assumptions.auc(np.random.default_rng(0).normal(size=100), y) < 0.7
    assert assumptions.auc(np.arange(10), np.zeros(10)) == 0.5


def test_other_sensor_flagged_and_switching_kpi_finds_the_real_lever():
    df = breaks.sim("fail_not_kpi", 0)[["a", "b", "y", "vib", "failure"]]
    d = pipeline.analyse(df, "y", ["a", "b"], ["a", "b"])["failure_driver"]
    assert d["flagged"] and d["best"] == "vib" and d["best_auc"] > 0.9 > 0.6 > d["kpi_auc"]
    r = pipeline.analyse(df, "vib", ["a", "b"], ["a", "b"])
    best = next(x for x in r["recommendation"] if x["fix"])
    real = breaks.true_cut("fail_not_kpi", 0, "b", best["fix"]["pct"], r["units"]["b"]["nominal"])
    assert best["variable"] == "b" and abs(real - best["fix"]["rel_reduction"]) < 0.05


def test_not_flagged_when_kpi_is_the_driver_or_failure_is_derived():
    df = breaks.sim("control", 0)[["a", "b", "y", "failure"]]
    assert not pipeline.analyse(df, "y", ["a", "b"], ["a", "b"])["failure_driver"]["flagged"]
    assert pipeline.analyse(df.drop(columns="failure"), "y", ["a", "b"])["failure_driver"] is None
