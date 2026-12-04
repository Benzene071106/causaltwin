"""Red-team plants (scripts/redteam/breaks.py), each breaking one twin assumption, run
through the upload pipeline. Before the structure checks (4 Dec) the twin gave a confident
wrong answer on each; these tests lock what it does now."""
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "redteam"))
warnings.filterwarnings("ignore")
breaks = pytest.importorskip("breaks")


def test_control_plant_unchanged_and_unflagged():
    o = breaks.run("control", 0)
    assert o["pick"] == "a" and abs(o["pred_cut"] - o["true_cut"]) < 0.03
    assert o["structure_ok"] and o["plan"] == "single"


def test_closed_loop_now_predicted_correctly():
    # before: predicted 53%, real 22%
    o = breaks.run("controller", 0)
    assert "feedback" in o["flags"]["a"]
    assert o["pick"] == "a" and abs(o["pred_cut"] - o["true_cut"]) < 0.05


def test_coarse_logging_says_cannot_tell_not_maintenance():
    o = breaks.run("coarse", 0)
    assert o["plan"] == "cannot_tell" and "same_step" in o["flags"]["a"]


def test_same_step_effect_flagged_as_unconfirmed():
    o = breaks.run("same_step", 0)
    assert o["plan"] == "cannot_tell" and not o["structure_ok"]


def test_hidden_confounder_no_longer_a_confident_fix():
    o = breaks.run("hidden_confounder", 0)
    assert o["plan"] == "cannot_tell" and not o["structure_ok"]


def test_u_shape_flagged_and_never_past_the_turn():
    o = breaks.run("u_shape_offset", 0)
    assert "curvature" in o["flags"]["a"] and not o["structure_ok"]
    assert o["plan"] != "single" or o["pct"] >= -10.5  # optimum at a = 9, i.e. -10% of 10
