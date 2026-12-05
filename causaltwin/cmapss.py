"""NASA C-MAPSS turbofan data (FD001): our plant-change alarm on real engine wear.

FD001: 100 simulated turbofan engines run from healthy to failure, one operating
condition, one fault mode (HPC degradation: the high-pressure compressor loses
efficiency). Source: Saxena, Goebel, Simon & Eklund (2008), NASA Prognostics Data
Repository. File used: train_FD001.txt (run-to-failure, so the failure cycle is known).

Our twist on this data set. C-MAPSS is usually used for remaining-useful-life regression.
We use it to test the idea behind the stale-fix alarm on data we did not generate:
  1. Learn the engine's sensor relationships (PCMCI+, same-cycle and lag-1 links) on
     the HEALTHY first part of life of 50 engines.
  2. Each sensor gets a structural equation. As the compressor wears, the physics
     linking the sensors changes, so the equations stop fitting. The alarm watches
     their standardised errors, like the plant-change alarm on the simulated machine.
  3. On the other 50 engines: how many cycles before failure does it fire, how often
     does it fire falsely in the healthy part, and WHICH relationship breaks first?
     FD001's fault mode is known (HPC degradation), so "which" can be checked against
     the sensors that sit at the compressor.
Baseline: the same window statistic on the raw sensors (a dashboard watching levels).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {  # Saxena et al. (2008), Table 2
    "s2": "T24 LPC outlet temp", "s3": "T30 HPC outlet temp", "s4": "T50 LPT outlet temp",
    "s7": "P30 HPC outlet pressure", "s8": "Nf fan speed", "s9": "Nc core speed",
    "s11": "Ps30 HPC outlet static pressure", "s12": "phi fuel flow / Ps30",
    "s13": "NRf corrected fan speed", "s14": "NRc corrected core speed", "s15": "BPR bypass ratio",
    "s17": "htBleed bleed enthalpy", "s20": "W31 HPT coolant bleed", "s21": "W32 LPT coolant bleed",
}
SENSORS = list(NAMES)
HPC = {"s3", "s7", "s11", "s12"}   # sensors measured at the high-pressure compressor outlet
COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]


def load(path: str | Path) -> pd.DataFrame:
    a = np.loadtxt(path)
    df = pd.DataFrame(a, columns=COLS)
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df["life"] = df.groupby("unit")["cycle"].transform("max")
    df["to_failure"] = df["life"] - df["cycle"]
    return df


def healthy(df: pd.DataFrame, frac: float = 0.3) -> pd.DataFrame:
    return df[df["cycle"] <= np.ceil(frac * df["life"])]


def standardiser(ref: pd.DataFrame):
    mu, sd = ref[SENSORS].mean(), ref[SENSORS].std()
    return lambda d: (d[SENSORS] - mu) / sd


def stack(df: pd.DataFrame, z) -> pd.DataFrame:
    """Engines one after the other (for discovery). Boundaries add a handful of false
    lag-1 pairs out of thousands of rows."""
    return pd.concat([z(g) for _, g in df.groupby("unit")], ignore_index=True)


def window_stat(z: pd.DataFrame, w: int) -> pd.DataFrame:
    """Trailing mean of squared standardised errors per equation (per sensor)."""
    return z.pow(2).rolling(w, min_periods=w).mean()


def first_alarm(stat: pd.DataFrame, thr: pd.Series, k: int = 3) -> tuple[float, str | None]:
    """First row where any column has stayed above its threshold for k rows in a row.
    Returns (row position, column that crossed first)."""
    over = stat.gt(thr, axis=1).to_numpy()
    run = np.zeros(over.shape[1], int)
    for i in range(len(over)):
        run = np.where(over[i], run + 1, 0)
        if (run >= k).any():
            cols = np.where(run >= k)[0]
            vals = stat.iloc[i, cols] / thr.iloc[cols]
            return float(i), str(vals.idxmax())
    return np.inf, None


# ---------------------------------------------------------------- alarm v2 (3 Dec)
# Menu of window statistics offered to BOTH monitors (ours and the level baseline).
# All take signals already scaled to healthy unit variance (z / healthy sd).
#   msq        per column, trailing mean of squares (the original v1 statistic)
#   drift      per column, w * (trailing mean)^2: a slow shift adds up instead of being
#              swamped by the noise variance, chi-square(1) under healthy noise
#   drift_sum  one column: sum of the per-column drift statistics
#   drift_maha one column: w * m' S^-1 m, m = trailing mean vector, S = healthy correlation
#              (Hotelling-style; uses the correlation between columns)
STATS = ("msq", "drift", "drift_sum", "drift_maha")


def drift_stat(s: pd.DataFrame, w: int) -> pd.DataFrame:
    return s.rolling(w, min_periods=w).mean().pow(2) * w


def pooled_stat(s: pd.DataFrame, w: int, corr: np.ndarray | None = None) -> pd.DataFrame:
    """One combined statistic per row. corr=None: plain sum over columns."""
    m = s.rolling(w, min_periods=w).mean().to_numpy()
    if corr is None:
        v = (m ** 2).sum(axis=1) * w
    else:
        v = np.einsum("ij,jk,ik->i", m, np.linalg.pinv(corr), m) * w
    return pd.DataFrame({"pooled": v}, index=s.index)


def make_stat(s: pd.DataFrame, how: str, w: int, corr: np.ndarray | None = None) -> pd.DataFrame:
    if how == "msq":
        return window_stat(s, w)
    if how == "drift":
        return drift_stat(s, w)
    if how == "drift_sum":
        return pooled_stat(s, w, None)
    if how == "drift_maha":
        return pooled_stat(s, w, corr)
    raise ValueError(f"unknown statistic {how!r}")


def first_alarm_union(parts: list[tuple[pd.DataFrame, pd.Series]], k: int = 3) -> tuple[float, str | None]:
    """Earliest alarm over several monitors that run side by side."""
    best = (np.inf, None)
    for stat, thr in parts:
        i, name = first_alarm(stat, thr, k)
        if i < best[0]:
            best = (i, name)
    return best


def calibrate_factor(cal: list[list[tuple[pd.DataFrame, pd.Series]]], k: int, fa_max: int,
                     step: float = 0.05, top: float = 40.0) -> float:
    """Smallest common factor on all thresholds such that at most fa_max learning engines
    alarm inside their healthy cycles. cal: one list of (stat, thr) monitors per engine."""
    for f in np.arange(1.0, top, step):
        n = sum(np.isfinite(first_alarm_union([(s, t * f) for s, t in eng], k)[0]) for eng in cal)
        if n <= fa_max:
            return float(round(f, 4))
    return float(top)


def outcome(alarm_row: float, life: int, healthy_frac: float = 0.3) -> dict:
    """Classify one engine. alarm_row is the 0-based row of the first alarm (inf = none);
    cycles are 1-based. Caught = after the healthy part, lead = cycles left to failure."""
    healthy_end = int(np.ceil(healthy_frac * life))
    if np.isinf(alarm_row):
        return {"status": "missed", "alarm_cycle": None, "lead": None}
    cyc = int(alarm_row) + 1
    if alarm_row < healthy_end:
        return {"status": "false", "alarm_cycle": cyc, "lead": None}
    return {"status": "caught", "alarm_cycle": cyc, "lead": life - cyc}


def summarise(outcomes: list[dict]) -> dict:
    leads = [o["lead"] for o in outcomes if o["status"] == "caught"]
    return {"engines": len(outcomes), "caught": len(leads),
            "false": sum(o["status"] == "false" for o in outcomes),
            "missed": sum(o["status"] == "missed" for o in outcomes),
            "lead_median": float(np.median(leads)) if leads else None,
            "lead_p10": float(np.quantile(leads, 0.1)) if leads else None}


def select_key(summary: dict) -> tuple:
    """Pre-registered selection rule: most caught, then fewest false alarms, then longest
    median lead. Python's max() keeps the first of exact ties (menu order)."""
    return (summary["caught"], -summary["false"], summary["lead_median"] or -1.0)


def load_truncated(path: str | Path, rul_path: str | Path) -> pd.DataFrame:
    """test_FDxxx: records stop before failure; RUL_FDxxx gives the cycles that were left.
    life = last recorded cycle + RUL, so outcome() measures lead to the true failure."""
    df = load(path)
    rul = np.loadtxt(rul_path).astype(int)
    last = df.groupby("unit")["cycle"].transform("max")
    df["life"] = last + df["unit"].map(lambda u: rul[u - 1])
    df["to_failure"] = df["life"] - df["cycle"]
    return df


def commissioned(zz: pd.DataFrame, c: int = 30) -> pd.DataFrame:
    """Remove one engine's own offset: re-centre on the mean of its first c cycles."""
    return zz - zz.iloc[:c].mean()


# ---------------------------------------------------------------- six conditions (round 3)
def condition(df: pd.DataFrame) -> pd.Series:
    """Operating condition id. FD002/FD004 fly 6 conditions; op1 (altitude, kft) alone
    separates them once rounded (0, 10, 20, 25, 35, 42)."""
    return df["op1"].round().astype(int)


class ConditionNormaliser:
    """Per-condition mean and sd of each sensor, fitted on healthy learning cycles.
    Sensors that are (almost) constant inside any condition are dropped (sd < min_sd)."""

    def __init__(self, ref: pd.DataFrame, sensors: list[str] = SENSORS, min_sd: float = 1e-3):
        c = condition(ref)
        self.mu = ref[sensors].groupby(c).mean()
        self.sd = ref[sensors].groupby(c).std()
        self.sensors = [s for s in sensors if (self.sd[s] > min_sd).all()]

    def __call__(self, d: pd.DataFrame) -> pd.DataFrame:
        c = condition(d)
        if not c.isin(self.mu.index).all():
            raise ValueError(f"unknown operating condition(s): {sorted(set(c) - set(self.mu.index))}")
        mu = self.mu.loc[c, self.sensors].to_numpy()
        sd = self.sd.loc[c, self.sensors].to_numpy()
        return pd.DataFrame((d[self.sensors].to_numpy() - mu) / sd, columns=self.sensors, index=d.index)


def global_normaliser(ref: pd.DataFrame, sensors: list[str]):
    mu, sd = ref[sensors].mean(), ref[sensors].std()
    return lambda d: (d[sensors] - mu) / sd
