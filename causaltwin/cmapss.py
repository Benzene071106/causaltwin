"""NASA C-MAPSS turbofan data (FD001): our plant-change alarm on real engine wear.

FD001: 100 simulated turbofan engines run from healthy to failure, one operating
condition, one fault mode (HPC degradation: the high-pressure compressor loses
efficiency). Source: Saxena, Goebel, Simon & Eklund (2008), NASA Prognostics Data
Repository. File used: train_FD001.txt (run-to-failure, so the failure cycle is known).

Our twist on this data set. Rivals use C-MAPSS for remaining-useful-life regression.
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
