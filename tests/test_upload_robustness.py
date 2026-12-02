"""Uploaded CSVs must never crash the app: every bad input becomes a ValueError with a
readable message (shown to the user), and every survivable input reaches an answer."""
import numpy as np
import pandas as pd
import pytest

from causaltwin import events, pipeline, validate


def sensors(n=300, k=3, seed=0, tz=None):
    rng = np.random.default_rng(seed)
    d = {"timestamp": pd.date_range("2026-01-01", periods=n, freq="min", tz=tz).astype(str)}
    for i in range(k):
        d[f"s{i}"] = rng.normal(size=n).cumsum()
    return pd.DataFrame(d)


def csv(df):
    return df.to_csv(index=False).encode()


def run_all(sb, eb=None):
    s = validate.read_csv(sb, "sensor", max_rows=6000)
    e = validate.read_csv(eb, "event") if eb else None
    frame, _ = events.ingest(s, e)
    frame, notes = validate.clean_frame(frame)
    cols = [c for c in frame.columns if c != "failure"]
    return pipeline.analyse(frame, cols[-1], cols[:-1], None), notes


@pytest.mark.parametrize("raw, msg", [
    (b"", "empty"),
    (b"   \n", "empty"),
    (b"timestamp,a,b\n", "no data rows"),
    (bytes(range(256)) * 20, "binary"),
    (b"timestamp,a\n2026-01-01,x\n2026-01-02,y\n", "Non-numeric"),
    (b"timestamp,a,b\nnotadate,1,2\nfoo,3,4\n", "timestamps"),
])
def test_bad_sensor_files_give_readable_errors(raw, msg):
    with pytest.raises(ValueError, match=msg):
        run_all(raw)


@pytest.mark.parametrize("n", [3, 20, 99])
def test_too_few_rows_rejected(n):
    with pytest.raises(ValueError, match="at least 100"):
        run_all(csv(sensors(n)))


def test_single_column_rejected():
    with pytest.raises(ValueError, match="two usable"):
        run_all(csv(sensors(k=1)))


@pytest.mark.parametrize("eb, msg", [
    (b"time,kind\n2026-01-01 00:05,m\n", "needs columns"),
    (b"timestamp,event\nxx,maint\n", "timestamps"),
])
def test_bad_event_files(eb, msg):
    with pytest.raises(ValueError, match=msg):
        run_all(csv(sensors()), eb)


def test_too_many_event_types_rejected_before_work():
    ev = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=300, freq="min").astype(str),
                       "event": [f"t{i}" for i in range(300)]})
    with pytest.raises(ValueError, match="event types"):
        run_all(csv(sensors()), csv(ev))


def test_missing_infinite_huge_and_constant_values_are_repaired_and_reported():
    s = sensors(k=4)
    s.loc[5:50, "s0"] = np.nan
    s.loc[60, "s1"] = np.inf
    s["s2"] = 1.0                       # constant: dropped
    s.loc[7, "s3"] = 1e308              # overflow risk: dropped
    r, notes = run_all(csv(s))
    text = " ".join(notes)
    assert "'s2'" in text and "never changes" in text
    assert "'s3'" in text and "1e12" in text
    assert "interpolation" in text
    assert isinstance(r["sentence"], str)


def test_mostly_empty_column_dropped():
    s = sensors(k=3)
    s.loc[:200, "s0"] = np.nan
    _, notes = run_all(csv(s))
    assert any("'s0'" in n and "half" in n for n in notes)


def test_encodings_separators_and_bom():
    s = sensors()
    s.columns = ["timestamp", "température", "s1", "s2"]
    for raw in (s.to_csv(index=False).encode("latin-1"),
                s.to_csv(index=False, sep=";").encode(),
                s.to_csv(index=False, sep="\t").encode(),
                b"\xef\xbb\xbf" + s.to_csv(index=False).encode()):
        df = validate.read_csv(raw, "sensor")
        assert list(df.columns) == list(s.columns)


def test_timezones_mixed_between_files():
    ev = b"timestamp,event\n2026-01-01 00:05,maint\n2026-01-01 01:00,maint\n"
    frame, rep = events.ingest(validate.read_csv(csv(sensors(tz="UTC")), "s"), validate.read_csv(ev, "e"))
    assert rep["event_types"] == {"maint": 2} and "evt_maint" in frame


def test_html_in_column_names_survives_as_text():
    s = sensors()
    s.columns = ["timestamp", "<script>alert(1)</script>", "ü 温度", "a" * 500]
    r, _ = run_all(csv(s))
    assert isinstance(r["sentence"], str)


def test_row_cap_reads_only_what_is_needed():
    df = validate.read_csv(csv(sensors(n=500)), "sensor", max_rows=100)
    assert len(df) == 101
