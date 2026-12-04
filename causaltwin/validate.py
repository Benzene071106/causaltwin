"""Input checks for data the app has never seen (an uploaded CSV).

Everything here raises ValueError with a message written for the person who uploaded the
file, so the page can show it as is. Nothing is silently invented: missing values are
filled only by linear interpolation between real neighbours, and every repair is reported.
"""
from __future__ import annotations

import csv
import io
import re

import numpy as np
import pandas as pd

MIN_ROWS = 100           # PCMCI with lags up to 3 needs real history; fewer rows give noise
MAX_NAN_SHARE = 0.5      # a column more than half empty is dropped, not interpolated
MIN_ABS = 1e-9           # below this the twin's numerical tolerances treat a column as constant
MAX_ABS = 1e12           # beyond this, squares overflow float64 in the partial-correlation tests


def read_csv(raw: bytes, what: str, max_rows: int | None = None) -> pd.DataFrame:
    """Parse an uploaded CSV. Accepts UTF-8 (with or without BOM) or Latin-1 text and
    comma, semicolon or tab separators. Reads at most `max_rows` + 1 rows, so a caller
    can tell that rows were cut."""
    if not raw or not raw.strip():
        raise ValueError(f"The {what} file is empty.")
    text = None
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):        # Excel "Unicode text" / UTF-16 exports
        try:
            text = raw.decode("utf-16")
        except UnicodeDecodeError:
            text = None
    if text is None:
        if b"\x00" in raw[:4096]:
            raise ValueError(f"The {what} file is not a text CSV (it contains binary data).")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    sep = None
    first, _, rest = text.lstrip("\ufeff").partition("\n")
    m = re.fullmatch(r"\s*sep=(.)\s*", first)
    if m:                                            # Excel's "sep=;" hint line
        sep, text = m.group(1), rest
    if sep is None:
        try:
            sep = csv.Sniffer().sniff(text[:4096], delimiters=",;\t").delimiter
        except csv.Error:
            sep = ","
    nrows = None if max_rows is None else max_rows + 1
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, nrows=nrows)
        if sep != "," and _decimal_comma(df):           # European export: 12,5 means 12.5
            df = pd.read_csv(io.StringIO(text), sep=sep, nrows=nrows, decimal=",")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as e:
        raise ValueError(f"The {what} file could not be read as a CSV ({str(e).splitlines()[0]}).") from None
    if df.shape[1] == 0 or len(df) == 0:
        raise ValueError(f"The {what} file has a header but no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError(f"The {what} file has duplicate column names. Give every column a unique name.")
    return df


_DEC_COMMA = re.compile(r"^[-+]?\d*,\d+([eE][-+]?\d+)?$")


def _decimal_comma(df: pd.DataFrame) -> bool:
    """True when some text column holds numbers written with a decimal comma (12,5) in nearly
    every row: the file was saved with a European number format."""
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
            t = df[c].dropna().astype(str).str.strip()
            if len(t) and t.str.match(_DEC_COMMA).mean() >= 0.95:
                return True
    return False


TIME_NAMES = ("timestamp", "time", "date", "datetime", "date_time", "time_stamp", "ts")
INDEX_NAMES = ("unnamed: 0", "index", "idx", "id", "row", "row_id", "udi")
FAILURE_WORDS = {"0": 0, "1": 1, "no": 0, "yes": 1, "false": 0, "true": 1, "n": 0, "y": 1,
                 "ok": 0, "fail": 1, "failure": 1, "failed": 1}
MIN_NUMERIC_SHARE = 0.95   # a text column whose values are numbers this often is a numeric column
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")


def _key(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def find_time_column(df: pd.DataFrame, time_col: str = "timestamp") -> str | None:
    """The column that holds the time: `time_col` itself, else the first whose name is a usual
    time name in any case (Timestamp, time, Date, DateTime, ...)."""
    if time_col in df.columns:
        return time_col
    return next((c for c in df.columns if _key(c) in TIME_NAMES), None)


def _as_number(s: pd.Series) -> pd.Series | None:
    """A text column as numbers when nearly all of its values are numbers (thousands
    separators such as 1,234.5 allowed); None when it is really text."""
    t = s.dropna().astype(str).str.strip()
    if t.empty:
        return None
    t = t.where(~t.str.match(_THOUSANDS), t.str.replace(",", "", regex=False))
    num = pd.to_numeric(t, errors="coerce")
    if num.notna().mean() < MIN_NUMERIC_SHARE:
        return None
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", "", regex=False)
                         .where(s.notna()), errors="coerce")


def _is_row_counter(name: str, s: pd.Series) -> bool:
    """A row number or record id: named like one, or whole numbers that rise by exactly 1."""
    if _key(name) in INDEX_NAMES:
        return True
    x = s.dropna().to_numpy(dtype=float)
    return len(x) > 2 and bool(np.all(x == np.round(x))) and bool(np.all(np.diff(x) == 1))


def tidy_upload(df: pd.DataFrame, what: str, time_col: str = "timestamp",
                event_col: str | None = None, failure_col: str = "failure") -> tuple[pd.DataFrame, list[str]]:
    """Make an uploaded table usable instead of rejecting it, and say what changed:

    - a time column named Timestamp / time / date / ... becomes `time_col`;
    - (event file) an Event / event_type column becomes `event_col`;
    - text columns that are numbers (thousands separators allowed) become numbers;
    - a failure column of yes/no, true/false, ok/fail becomes 0/1;
    - other text columns (machine id, product type) and row counters (an exported index,
      a record id rising by 1) are left out, because they are not measurements.
    Returns (frame, notes)."""
    notes: list[str] = []
    d = df.copy()
    tc = find_time_column(d, time_col)
    if tc is not None and tc != time_col:
        d = d.rename(columns={tc: time_col})
        notes.append(f"Column '{tc}' used as the time column.")
    if event_col is not None:
        if event_col not in d.columns:
            ec = next((c for c in d.columns if _key(c) in (event_col, event_col + "_type", event_col + "s")), None)
            if ec is not None:
                d = d.rename(columns={ec: event_col})
                notes.append(f"Column '{ec}' used as the event column.")
        return d, notes
    fc = next((c for c in d.columns if c != failure_col and _key(c) == failure_col), None)
    if fc is not None and failure_col not in d.columns:
        d = d.rename(columns={fc: failure_col})
        notes.append(f"Column '{fc}' used as the failure label.")
    drop = {}
    for c in [c for c in d.columns if c != time_col]:
        s = d[c]
        if c == failure_col and not pd.api.types.is_numeric_dtype(s):
            m = s.dropna().astype(str).str.strip().str.lower().map(FAILURE_WORDS)
            if m.notna().all():
                d[c] = s.astype(str).str.strip().str.lower().map(FAILURE_WORDS).where(s.notna())
                notes.append(f"Failure column '{c}' read as 0/1 ({', '.join(sorted(set(s.dropna().astype(str).str.strip())))[:60]}).")
                continue
            raise ValueError(f"The '{c}' column must hold 0/1 (or yes/no, true/false) per sample.")
        if pd.api.types.is_bool_dtype(s):
            d[c] = s.astype(float)
            continue
        if not pd.api.types.is_numeric_dtype(s):
            num = _as_number(s)
            if num is None:
                drop[c] = "it holds text, not measurements"
                continue
            d[c] = num
            notes.append(f"Column '{c}' read as numbers.")
        if c != failure_col and _is_row_counter(c, d[c]):
            drop[c] = "it is a row number or record id, not a measurement"
    if drop:
        d = d.drop(columns=list(drop))
        notes += [f"Column '{c}' not analysed: {why}." for c, why in drop.items()]
    return d, notes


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
    for k in keep:
        if k in f.columns and f[k].isna().any():
            raise ValueError(f"The '{k}' column has {int(f[k].isna().sum()):,} empty or non-numeric cells. "
                             "Fill each with 0 (no failure) or 1 (failure).")
    drop = {}
    for c in f.columns:
        if c in keep:
            continue
        x = f[c]
        if x.isna().mean() > MAX_NAN_SHARE:
            drop[c] = "more than half of its values are missing"
        elif x.abs().max() > MAX_ABS:
            drop[c] = "values beyond ±1e12 (rescale it, e.g. to thousands)"
        elif 0 < x.abs().max() < MIN_ABS:
            drop[c] = "all values are below 1e-9 (rescale it, e.g. to micro-units)"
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
