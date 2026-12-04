"""Locks the red-team findings: each scenario must keep reproducing the documented
behaviour, so a later fix shows up as a test change rather than a silent drift."""
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "redteam"))
warnings.filterwarnings("ignore")
breaks = pytest.importorskip("breaks")


def test_control_plant_is_answered_correctly():
    o = breaks.run("control", 0)
    assert o["pick"] == "a" and abs(o["pred_cut"] - o["true_cut"]) < 0.03


def test_closed_loop_overpromises():
    o = breaks.run("controller", 0)
    assert o["pick"] == "a" and o["pred_cut"] > 0.5 and o["true_cut"] < 0.3


def test_coarse_logging_gives_call_maintenance():
    o = breaks.run("coarse", 0)
    assert o["plan"] == "maintenance" and o["kpi_causes"] == []


def test_hidden_confounder_named_as_cause():
    o = breaks.run("hidden_confounder", 0)
    assert "a" in o["kpi_causes"] and o["effects"]["a"] > 0.3   # truth: a has no effect


def test_u_shape_overpromises():
    o = breaks.run("u_shape_offset", 0)
    assert o["pred_cut"] > 0.5 and o["true_cut"] < 0.35
