"""Hostile and odd uploads (break-it pass 3, 4 Dec): each case below used to crash with a raw
pandas message, analyse the wrong columns, or change the data without saying so."""
import io

import numpy as np
import pandas as pd
import pytest

from causaltwin import events, pipeline, validate


def sensors(n=300, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n).cumsum() * 0.1 + 10
    y = 50 + np.r_[0, 1.5 * (a[:-1] - 10)] + rng.normal(size=n)
    return pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
                         "a": a, "b": rng.normal(size=n) + 5, "y": y})


def page(raw, raw_ev=None):
    s, notes = validate.tidy_upload(validate.read_csv(raw, "sensor", max_rows=2000), "sensor")
    e = None
    if raw_ev is not None:
        e, _ = validate.tidy_upload(validate.read_csv(raw_ev, "event"), "event", event_col="event")
    frame, rep = events.ingest(s, e)
    frame, fixes = validate.clean_frame(frame)
    return frame, rep, notes + rep["notes"] + fixes


def test_european_semicolon_decimal_comma_is_read_as_numbers():
    df = sensors()
    frame, _, _ = page(df.to_csv(index=False, sep=";", decimal=",").encode())
    assert list(frame.columns) == ["a", "b", "y"]
    np.testing.assert_allclose(frame["a"].to_numpy(), df["a"].to_numpy(), rtol=1e-12)


def test_semicolon_file_with_dot_decimals_unchanged():
    df = sensors()
    frame, _, _ = page(df.to_csv(index=False, sep=";").encode())
    np.testing.assert_allclose(frame["y"].to_numpy(), df["y"].to_numpy(), rtol=1e-12)


def test_excel_sep_hint_line_is_skipped():
    df = sensors()
    frame, _, _ = page(b"sep=;\n" + df.to_csv(index=False, sep=";").encode())
    assert list(frame.columns) == ["a", "b", "y"] and len(frame) == len(df)


@pytest.mark.parametrize("codec", ["utf-16", "utf-16-be"])
def test_utf16_export_is_read(codec):
    df = sensors()
    raw = df.to_csv(index=False, sep="\t").encode(codec)
    if codec == "utf-16-be":
        raw = b"\xfe\xff" + raw
    frame, _, _ = page(raw)
    assert list(frame.columns) == ["a", "b", "y"]


def test_binary_still_rejected():
    with pytest.raises(ValueError, match="binary"):
        validate.read_csv(bytes(range(256)) * 4, "sensor")


def test_failure_column_with_blanks_gives_plain_message():
    df = sensors()
    df["failure"] = (df["y"] > df["y"].quantile(0.9)).astype(float)
    df.loc[::9, "failure"] = np.nan
    with pytest.raises(ValueError, match="'failure' column has 34 empty"):
        page(df.to_csv(index=False).encode())


def test_tiny_valued_column_is_dropped_and_reported():
    df = sensors()
    df["a"] = df["a"] * 1e-15
    frame, _, notes = page(df.to_csv(index=False).encode())
    assert "a" not in frame.columns
    assert any("below 1e-9" in n for n in notes)


def test_json_round_trip_keeps_small_values():
    """The page hands the frame to the cached analysis as JSON; 10 decimals (pandas' default)
    rounded micro-scale sensors to a few digits."""
    f = pd.DataFrame({"v": np.linspace(1e-8, 9e-8, 50) + 1.23456789e-9})
    back = pd.read_json(io.StringIO(f.to_json(orient="split", double_precision=15)), orient="split")
    np.testing.assert_allclose(back["v"].to_numpy(), f["v"].to_numpy(), rtol=1e-6)


def test_unsorted_rows_are_sorted_and_reported():
    df = sensors().sample(frac=1, random_state=3)
    frame, _, notes = page(df.to_csv(index=False).encode())
    np.testing.assert_allclose(frame["a"].to_numpy(), sensors()["a"].to_numpy())
    assert any("not in time order" in n for n in notes)


def test_sorted_file_has_no_order_note():
    _, _, notes = page(sensors().to_csv(index=False).encode())
    assert not notes


def test_duplicate_timestamps_reported():
    df = sensors()
    df["timestamp"] = np.repeat(df["timestamp"].iloc[: len(df) // 2].to_numpy(), 2)
    _, _, notes = page(df.to_csv(index=False).encode())
    assert any("150 row(s) repeat an earlier timestamp" in n for n in notes)


def test_rows_without_timestamp_left_out_not_moved_to_end():
    df = sensors()
    df["timestamp"] = df["timestamp"].astype(str)
    df.loc[[10, 20], "timestamp"] = ["", "N/A"]
    frame, rep, notes = page(df.to_csv(index=False).encode())
    assert rep["samples"] == len(df) - 2
    np.testing.assert_allclose(frame["a"].to_numpy(), df["a"].drop(index=[10, 20]).to_numpy())
    assert any("2 row(s) without a readable timestamp" in n for n in notes)


def test_events_before_first_sample_are_outside_range_not_step_zero():
    df = sensors()
    early = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=5, freq="h"), "event": "maint"})
    inside = pd.DataFrame({"timestamp": df["timestamp"].iloc[[100, 200]], "event": "maint"})
    ev = pd.concat([early, inside])
    frame, rep, _ = page(df.to_csv(index=False).encode(), ev.to_csv(index=False).encode())
    assert rep["events_outside_range"] == 5
    assert rep["event_types"] == {"maint": 2}
    assert frame["evt_maint"].iloc[0] == 0.0


def test_event_name_clashing_with_sensor_column_is_refused():
    df = sensors().rename(columns={"b": "evt_maint"})
    ev = pd.DataFrame({"timestamp": df["timestamp"].iloc[[100, 200]], "event": "maint"})
    with pytest.raises(ValueError, match="already has a column 'evt_maint'"):
        page(df.to_csv(index=False).encode(), ev.to_csv(index=False).encode())


def test_failure_events_replacing_failure_column_is_reported():
    df = sensors()
    df["failure"] = 0
    ev = pd.DataFrame({"timestamp": df["timestamp"].iloc[::30], "event": "failure"})
    frame, _, notes = page(df.to_csv(index=False).encode(), ev.to_csv(index=False).encode())
    assert frame["failure"].sum() == 10
    assert any("failure column was replaced" in n for n in notes)


def test_hostile_strings_end_to_end_do_not_crash():
    df = sensors().rename(columns={"a": "=cmd|' /C calc'!A0", "b": "<script>alert(1)</script>"})
    frame, _, _ = page(df.to_csv(index=False).encode())
    r = pipeline.analyse(frame, "y", ["=cmd|' /C calc'!A0", "<script>alert(1)</script>"], kpi_bad="high")
    assert r["recommendation"]
