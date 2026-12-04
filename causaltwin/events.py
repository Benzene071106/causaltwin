"""Heterogeneous data: sensor time series plus a log of discrete, timestamped events.

Plants record two kinds of data: sensors sampled on a clock, and events that happen at
irregular times (maintenance done, an alarm fired, a shift changed, a machine failed).
CausalTwin turns each event type into a time series the causal engine can use: an
*event intensity* that jumps by 1 when the event happens and then fades with a chosen
half-life. "Maintenance 20% more often" is then a shift of that intensity's mean level,
which the twin can simulate like any setpoint.

The demo machine (generate) adds three event types to the simulated machine, each a
different trap, and logs failures as events too:
  maintenance   - scheduled, lowers bearing stress for a while: a REAL cause
  fan_alarm     - fires when fan current runs high: a SYMPTOM of heat, not a cause
  shift_change  - every 8 hours, does nothing: a distractor
ALL DEMO DATA IS SIMULATED.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import simulator
from .validate import to_naive_utc

EVENT_PREFIX = "evt_"
MAX_EVENT_TYPES = 12          # each type becomes a model input; more is not analysable live
START = pd.Timestamp("2026-11-01 00:00")
STEP = pd.Timedelta(minutes=1)
MAINT_EFFECT, MAINT_TAU = -1.2, 40.0       # model units on bearing stress, decay in steps


def maintenance_times(rng, T: int, every: float) -> np.ndarray:
    """Maintenance roughly every `every` steps (gaps uniform in 0.6-1.4 x every)."""
    t, out = rng.uniform(0, every), []
    while t < T:
        out.append(int(t))
        t += rng.uniform(0.6, 1.4) * every
    return np.asarray(out, dtype=int)


def maintenance_effect(times: np.ndarray, T: int) -> np.ndarray:
    eff = np.zeros(T)
    t = np.arange(T)
    for k in times:
        m = t >= k
        eff[m] += MAINT_EFFECT * np.exp(-(t[m] - k) / MAINT_TAU)
    return eff


def generate(seed: int = 11, T: int = 3000, maint_every: float = 150.0,
             maint_scale: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Simulated machine (regime 1) with an event log. `maint_scale` > 1 makes maintenance
    that many times more frequent with the same random draws otherwise (for checking a fix).

    Returns (sensors, events, truth). Sensors are in physical units with a timestamp
    column; failures appear only in the event log, as they would in a real plant."""
    rng = np.random.default_rng(seed + 1)
    mt = maintenance_times(rng, T, maint_every / maint_scale)
    cfg = simulator.SimConfig(seed=seed, T=T, regime_change_t=10**6)
    df = simulator.simulate(cfg, exog={simulator.KPI: maintenance_effect(mt, T)})
    ts = START + STEP * np.arange(T)
    sensors = pd.DataFrame({"timestamp": ts})
    for v in simulator.VARIABLES:
        u = simulator.UNITS[v]
        sensors[v] = u["nominal"] + u["scale"] * df[v].to_numpy()
    fan = df["fan_current"].to_numpy()
    high = fan > np.quantile(fan, 0.9)
    alarm_t = np.where(high[1:] & ~high[:-1])[0] + 1          # rising edges only
    shift_t = np.arange(0, T, 480)
    fail_t = np.where(df["failure"].to_numpy() == 1)[0]
    ev = pd.concat([pd.DataFrame({"t": mt, "event": "maintenance"}),
                    pd.DataFrame({"t": alarm_t, "event": "fan_alarm"}),
                    pd.DataFrame({"t": shift_t, "event": "shift_change"}),
                    pd.DataFrame({"t": fail_t, "event": "failure"})])
    # events happen between samples: jitter within the minute so ingestion must align them
    jitter = pd.to_timedelta(rng.uniform(0, 59, len(ev)), unit="s")
    ev["timestamp"] = START + STEP * ev["t"].to_numpy() + jitter
    events = ev.sort_values("timestamp")[["timestamp", "event"]].reset_index(drop=True)
    truth = {"data_label": "SIMULATED - causaltwin/events.py, not real plant data",
             "kpi": simulator.KPI, "cause_events": ["maintenance"],
             "symptom_events": ["fan_alarm"], "distractor_events": ["shift_change"],
             "scheduled_events": ["maintenance", "shift_change"],
             "maintenance_effect": MAINT_EFFECT, "maintenance_tau": MAINT_TAU,
             "maintenance_every": maint_every, "seed": seed, "T": T,
             "fail_prob_mean": float(df["fail_prob"].mean())}
    return sensors, events, truth


def event_intensity(steps: np.ndarray, T: int, half_life: float) -> np.ndarray:
    """1 at each event step, fading by half every `half_life` steps; events add up."""
    out = np.zeros(T)
    lam = np.log(2) / half_life
    t = np.arange(T)
    for k in steps:
        m = t >= k
        out[m] += np.exp(-lam * (t[m] - k))
    return out


def ingest(sensors: pd.DataFrame, events: pd.DataFrame | None = None,
           time_col: str = "timestamp", event_col: str = "event",
           half_life: float = 30.0, failure_event: str = "failure") -> tuple[pd.DataFrame, dict]:
    """Align an event log with sensor samples and turn it into model inputs.

    Each event is assigned to the first sample at or after its timestamp; events before the
    first sample or after the last are counted in `events_outside_range` and left out. Rows
    without a timestamp are left out; unsorted rows are sorted (both reported in `notes`). Every event type
    becomes a column evt_<type> (intensity, see event_intensity). Events of type
    `failure_event` become a 0/1 `failure` column instead. Sensor columns must be numeric.
    Returns (frame indexed by step, report)."""
    s = sensors.copy()
    notes: list[str] = []
    if time_col in s.columns:
        s[time_col] = to_naive_utc(s[time_col], "sensor")
        n_missing = int(s[time_col].isna().sum())
        if n_missing:
            # a row without a time has no place in the series: sorting would move it to the end
            s = s[s[time_col].notna()]
            notes.append(f"{n_missing:,} row(s) without a readable timestamp left out.")
        if not s[time_col].is_monotonic_increasing:
            notes.append("Rows were not in time order; they were sorted by timestamp.")
        s = s.sort_values(time_col, kind="stable").reset_index(drop=True)
        n_dup = int(s[time_col].duplicated().sum())
        if n_dup:
            notes.append(f"{n_dup:,} row(s) repeat an earlier timestamp. Each row is treated as its own "
                         "sample, so check the file is not two machines or a doubled export mixed together.")
    num = s.drop(columns=[time_col], errors="ignore")
    bad = [c for c in num.columns if not pd.api.types.is_numeric_dtype(num[c])]
    if bad:
        raise ValueError(f"Non-numeric sensor columns: {bad}")
    out = num.reset_index(drop=True).astype(float)
    report = {"samples": len(out), "sensors": list(num.columns), "event_types": {},
              "events_outside_range": 0, "notes": notes}
    if events is None or len(events) == 0:
        return out, report
    if time_col not in s.columns:
        raise ValueError(f"Sensor file needs a '{time_col}' column to align events.")
    missing = [c for c in (time_col, event_col) if c not in events.columns]
    if missing:
        raise ValueError(f"The event file needs columns '{time_col}' and '{event_col}'; "
                         f"missing: {', '.join(missing)}.")
    e = events[[time_col, event_col]].dropna().copy()
    e[time_col] = to_naive_utc(e[time_col], "event")
    n_types = e[event_col].astype(str).nunique()
    if n_types > MAX_EVENT_TYPES + 1:
        raise ValueError(f"{n_types} different event types; at most {MAX_EVENT_TYPES} (plus 'failure') "
                         "can be analysed live. Merge rare types or drop them.")
    times = s[time_col].to_numpy()
    et = e[time_col].to_numpy()
    pos = np.searchsorted(times, et, side="left")
    # an event before the first sample (or after the last) has no sample to attach to; without the
    # first check every early event piled onto step 0 (red-team, 4 Dec)
    inside = (pos < len(s)) & (et >= times[0]) if len(s) else np.zeros(len(e), dtype=bool)
    report["events_outside_range"] = int((~inside).sum())
    e, pos = e[inside], pos[inside]
    T = len(out)
    for typ in sorted(e[event_col].astype(str).unique()):
        steps = pos[(e[event_col].astype(str) == typ).to_numpy()]
        report["event_types"][typ] = int(len(steps))
        if typ == failure_event:
            if "failure" in out.columns:
                notes.append("The sensor file's failure column was replaced by the failure events in the event file.")
            f = np.zeros(T, dtype=int)
            f[steps] = 1
            out["failure"] = f
        else:
            if EVENT_PREFIX + typ in out.columns:
                raise ValueError(f"The sensor file already has a column '{EVENT_PREFIX + typ}', the name given to "
                                 f"'{typ}' events. Rename that sensor column.")
            out[EVENT_PREFIX + typ] = event_intensity(steps, T, half_life)
    return out, report


def physical_units(df: pd.DataFrame) -> dict:
    """Units for uploaded data.

    A column that stays on one side of zero (a temperature in K, a flow, an event intensity)
    keeps "% of its mean level" as the move a person reads. A column that crosses zero
    (z-scored exports, centred signals, a pressure difference) has no meaningful "%", so its
    moves are in standard deviations (`basis: "sd"`, nominal = one SD, so 100 "%" = 1 SD).

    Every column also carries `sd`, its standard deviation as logged: levers are compared by
    how many SDs they must move, which no choice of unit or zero point can change (red-team,
    4 Dec: logging one lever in kelvin instead of degC flipped the recommended lever)."""
    out = {}
    for c in df.columns:
        x = df[c].astype(float)
        m, sd = float(x.mean()), float(x.std())
        sd = sd if sd > 1e-12 else 1.0
        one_sided = (x.min() >= 0 or x.max() <= 0) and abs(m) > 1e-9
        if one_sided:
            # |mean|: on a column with a negative level "+10%" must still mean a higher value
            out[c] = {"nominal": abs(m), "scale": 1.0, "unit": "", "sd": sd, "basis": "pct"}
        else:
            out[c] = {"nominal": sd, "scale": 1.0, "unit": "", "sd": sd, "basis": "sd"}
    return out
