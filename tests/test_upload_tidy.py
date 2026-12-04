"""Forgiving upload reading (red-team round 2, 4 Dec): real CSVs carry text ids, a 'Timestamp'
or 'date' column, thousands separators, yes/no failure flags and exported row numbers. Each is
handled and reported instead of rejecting the whole file, and nothing is invented."""
import numpy as np
import pandas as pd
import pytest

from causaltwin import events, pipeline, validate

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def sensors(n=300, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n).cumsum() * 0.1 + 10
    y = 50 + np.r_[0, 1.5 * (a[:-1] - 10)] + rng.normal(size=n)
    return pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=n, freq="min").astype(str),
                         "a": a, "b": rng.normal(size=n) + 5, "y": y})


def through_page(df, ev=None):
    """What the Your-data page does with an upload: read, tidy, ingest, clean."""
    s, notes = validate.tidy_upload(validate.read_csv(df.to_csv(index=False).encode(), "sensor",
                                                      max_rows=2000), "sensor")
    e = None
    if ev is not None:
        e, n2 = validate.tidy_upload(validate.read_csv(ev.to_csv(index=False).encode(), "event"), "event",
                                     event_col="event")
        notes += n2
    frame, rep = events.ingest(s, e)
    frame, fixes = validate.clean_frame(frame)
    return frame, rep, notes + fixes


@pytest.mark.parametrize("name", ["Timestamp", "time", "Date", "DateTime", " TIMESTAMP "])
def test_time_column_found_by_usual_names(name):
    df = sensors().rename(columns={"timestamp": name})
    ev = pd.DataFrame({"Time": df[name].iloc[[50, 150]], "Event": ["maintenance", "maintenance"]})
    frame, rep, notes = through_page(df, ev)
    assert "timestamp" not in frame.columns and list(frame.columns[:3]) == ["a", "b", "y"]
    assert rep["event_types"] == {"maintenance": 2}
    assert any("time column" in n for n in notes) and any("event column" in n for n in notes)


def test_text_columns_dropped_and_reported_not_rejected():
    df = sensors()
    df["machine"] = "M1"
    df["shift"] = np.where(np.arange(len(df)) % 2, "day", "night")
    frame, _, notes = through_page(df)
    assert set(frame.columns) == {"a", "b", "y"}
    assert any("'machine'" in n and "text" in n for n in notes)
    assert any("'shift'" in n for n in notes)


def test_numbers_written_as_text_are_read_as_numbers():
    df = sensors()
    raw = df["a"] * 1000
    df["a"] = raw.map(lambda v: f"{v:,.1f}")            # "10,123.4"
    frame, _, notes = through_page(df)
    assert np.allclose(frame["a"], raw.round(1))
    assert any("'a' read as numbers" in n for n in notes)


@pytest.mark.parametrize("words", [("no", "yes"), ("False", "True"), ("ok", "FAIL"), ("N", "Y")])
def test_failure_flags_as_words_become_0_1(words):
    df = sensors()
    f = np.zeros(len(df), dtype=int)
    f[::30] = 1
    df["Failure"] = np.where(f, words[1], words[0])
    frame, _, notes = through_page(df)
    assert frame["failure"].tolist() == f.tolist()
    assert any("failure label" in n for n in notes)
    if words[0] != "False":                 # pandas already reads True/False as booleans
        assert any("0/1" in n for n in notes)


def test_failure_column_with_other_words_is_a_readable_error():
    df = sensors()
    df["failure"] = np.where(np.arange(len(df)) % 3, "fine", "broken")
    with pytest.raises(ValueError, match="0/1"):
        through_page(df)


def test_row_numbers_and_record_ids_are_not_measurements():
    df = sensors()
    df.insert(0, "Unnamed: 0", np.arange(len(df)))     # pandas index exported with the file
    df["record"] = np.arange(1000, 1000 + len(df))     # id rising by exactly 1, any name
    df["rpm"] = np.round(1500 + 20 * np.random.default_rng(1).normal(size=len(df)))  # whole numbers, a real sensor
    frame, _, notes = through_page(df)
    assert "Unnamed: 0" not in frame and "record" not in frame and "rpm" in frame
    assert any("'record'" in n and "row number" in n for n in notes)


def test_numeric_input_passes_unchanged():
    df = sensors()
    tidy, notes = validate.tidy_upload(df, "sensor")
    pd.testing.assert_frame_equal(tidy, df)
    assert notes == []


def test_ai4i_file_as_downloaded_is_accepted():
    """The app's own real-data showcase file used to be rejected (text columns Product ID, Type)."""
    raw = (ROOT / "data" / "ai4i2020.csv").read_bytes()
    s, notes = validate.tidy_upload(validate.read_csv(raw, "sensor", max_rows=2000), "sensor")
    frame, _ = events.ingest(s, None)
    frame, _ = validate.clean_frame(frame)
    assert {"UDI", "Product ID", "Type"}.isdisjoint(frame.columns)
    assert "Torque [Nm]" in frame.columns and len(frame) == 2001
    r = pipeline.analyse(frame[["Air temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
                                "Process temperature [K]"]], "Process temperature [K]",
                         ["Air temperature [K]", "Rotational speed [rpm]", "Torque [Nm]"])
    assert isinstance(r["sentence"], str)


def test_upload_limits_are_small_enough_for_the_free_server_and_demo_unchanged():
    src = (ROOT / "views" / "sections" / "your_data.py").read_text()
    assert "UPLOAD_MAX_ROWS, UPLOAD_MAX_COLS = 2000, 10" in src
    assert "MAX_ROWS, MAX_COLS = 6000, 16" in src                     # demo machine path
    assert "max_rows=UPLOAD_MAX_ROWS" in src and "max_selections=_cap" in src
