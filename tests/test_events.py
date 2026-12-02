"""Unit tests for event ingestion (causaltwin/events.py) and the one-call pipeline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin import events, pipeline  # noqa: E402


def test_event_intensity_jumps_and_halves():
    x = events.event_intensity(np.array([2]), 10, half_life=2.0)
    assert x[:2].sum() == 0 and x[2] == pytest.approx(1.0)
    assert x[4] == pytest.approx(0.5) and x[6] == pytest.approx(0.25)
    y = events.event_intensity(np.array([2, 2]), 10, 2.0)
    assert y[2] == pytest.approx(2.0)                      # events add up


def test_ingest_aligns_events_to_next_sample_and_builds_failure():
    s = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=5, freq="min"),
                      "a": [1.0, 2, 3, 4, 5]})
    e = pd.DataFrame({"timestamp": ["2026-01-01 00:01:30", "2026-01-01 00:00:00",
                                    "2026-01-01 00:03:10", "2026-01-02 00:00:00"],
                      "event": ["maintenance", "failure", "failure", "maintenance"]})
    f, rep = events.ingest(s, e, half_life=1.0)
    assert list(f.columns) == ["a", "failure", "evt_maintenance"]
    assert f["failure"].tolist() == [1, 0, 0, 0, 1]         # 00:03:10 -> sample 00:04
    assert f["evt_maintenance"].iloc[2] == pytest.approx(1.0) and f["evt_maintenance"].iloc[1] == 0
    assert rep["events_outside_range"] == 1 and rep["event_types"] == {"failure": 2, "maintenance": 1}


def test_ingest_sorts_unsorted_sensors_and_rejects_text_columns():
    s = pd.DataFrame({"timestamp": ["2026-01-01 00:02", "2026-01-01 00:00", "2026-01-01 00:01"],
                      "a": [3.0, 1.0, 2.0]})
    f, _ = events.ingest(s)
    assert f["a"].tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="Non-numeric"):
        events.ingest(pd.DataFrame({"timestamp": ["2026-01-01"], "a": ["x"]}))
    with pytest.raises(ValueError, match="timestamp"):
        events.ingest(pd.DataFrame({"a": [1.0]}), pd.DataFrame({"timestamp": ["2026-01-01"], "event": ["x"]}))


def test_demo_generator_traps_and_labels():
    s, e, t = events.generate(11, T=1500)
    assert "SIMULATED" in t["data_label"]
    assert set(e.event) == {"maintenance", "fan_alarm", "shift_change", "failure"}
    assert "failure" not in s.columns                         # failures only in the event log
    s2, e2, t2 = events.generate(11, T=1500, maint_scale=1.5)
    assert (e2.event == "maintenance").sum() > (e.event == "maintenance").sum()
    assert t2["fail_prob_mean"] < t["fail_prob_mean"]          # more maintenance, fewer failures


def test_pipeline_finds_maintenance_and_rejects_alarm():
    s, e, _ = events.generate(11)
    f, _ = events.ingest(s, e)
    r = pipeline.analyse(f, "bearing_stress", ["load", "evt_maintenance", "fan_current"],
                         ["ambient_temp", "load", "coolant_flow", "spindle_speed",
                          "evt_maintenance", "evt_shift_change"])
    assert "evt_maintenance" in r["kpi_causes"] and r["total_effects"]["evt_maintenance"] < 0
    assert "evt_fan_alarm" not in r["kpi_causes"]
    assert "evt_fan_alarm" in r["correlation_flags"] and "evt_fan_alarm" in r["look_alikes"]
    assert "load" not in r["look_alikes"]                      # indirect cause, not a look-alike
    assert not r["failure_derived"]


def test_pipeline_without_failure_column_derives_one():
    s, _, _ = events.generate(12, T=1200)
    f, _ = events.ingest(s)
    r = pipeline.analyse(f, "bearing_stress", ["load"], ["load", "ambient_temp"])
    assert r["failure_derived"] and r["failure_rate"] == pytest.approx(0.1, abs=0.01)
