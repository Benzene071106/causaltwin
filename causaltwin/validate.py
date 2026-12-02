"""Input checks for data the app has never seen (an uploaded CSV).

Everything here raises ValueError with a message written for the person who uploaded the
file, so the page can show it as is. Nothing is silently invented: missing values are
filled only by linear interpolation between real neighbours, and every repair is reported.
"""
from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd

MIN_ROWS = 100           # PCMCI with lags up to 3 needs real history; fewer rows give noise
MAX_NAN_SHARE = 0.5      # a column more than half empty is dropped, not interpolated
MAX_ABS = 1e12           # beyond this, squares overflow float64 in the partial-correlation tests


def read_csv(raw: bytes, what: str, max_rows: int | None = None) -> pd.DataFrame:
    """Parse an uploaded CSV. Accepts UTF-8 (with or without BOM) or Latin-1 text and
    comma, semicolon or tab separators. Reads at most `max_rows` + 1 rows, so a caller
    can tell that rows were cut."""
    if not raw or not raw.strip():
        raise ValueError(f"The {what} file is empty.")
    if b"\x00" in raw[:4096]:
        raise ValueError(f"The {what} file is not a text CSV (it contains binary data).")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        sep = csv.Sniffer().sniff(text[:4096], delimiters=",;\t").delimiter
    except csv.Error:
        sep = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, nrows=None if max_rows is None else max_rows + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as e:
        raise ValueError(f"The {what} file could not be read as a CSV ({str(e).splitlines()[0]}).") from None
    if df.shape[1] == 0 or len(df) == 0:
        raise ValueError(f"The {what} file has a header but no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError(f"The {what} file has duplicate column names. Give every column a unique name.")
    return df


def to_naive_utc(s: pd.Series, what: str) -> pd.Series:
    """Parse timestamps; time-zone-aware values are converted to UTC so that sensor and
    event files written in different zones still line up."""
    try:
        return pd.to_datetime(s, utc=True, format="mixed").dt.tz_localize(None)
    except (ValueError, TypeError, OverflowError) as e:
        raise ValueError(f"Some timestamps in the {what} file could not be read "
                         f"({str(e).splitlines()[0][:120]}).") from None


def clean_frame(frame: pd.DataFrame, keep: tuple[str, ...] = ("failure",)) -> tuple[pd.DataFrame, list[str]]:
    """Make a numeric frame safe for discovery. Returns (frame, notes).

    - infinities count as missing;
    - columns more than half missing, constant, or with values beyond +-1e12 are dropped;
    - remaining gaps are filled by linear interpolation (edges by the nearest value);
    - at least MIN_ROWS rows and two usable columns are required."""
    notes: list[str] = []
    f = frame.replace([np.inf, -np.inf], np.nan)
    drop = {}
    for c in f.columns:
        if c in keep:
            continue
        x = f[c]
        if x.isna().mean() > MAX_NAN_SHARE:
            drop[c] = "more than half of its values are missing"
        elif x.abs().max() > MAX_ABS:
            drop[c] = "values beyond ±1e12 (rescale it, e.g. to thousands)"
        elif x.nunique(dropna=True) < 2:
            drop[c] = "it never changes"
    if drop:
        f = f.drop(columns=list(drop))
        notes += [f"Column '{c}' not analysed: {why}." for c, why in drop.items()]
    gaps = int(f.drop(columns=[k for k in keep if k in f.columns]).isna().sum().sum())
    if gaps:
        f = f.interpolate(limit_direction="both")
        notes.append(f"{gaps:,} missing values filled by linear interpolation between neighbouring samples.")
    if len(f) < MIN_ROWS:
        raise ValueError(f"Only {len(f)} rows. Causal discovery needs at least {MIN_ROWS} samples "
                         "over time to tell causes from coincidences.")
    if len([c for c in f.columns if c not in keep]) < 2:
        raise ValueError("At least two usable numeric columns are needed (a KPI and something that "
                         "might drive it).")
    return f, notes
