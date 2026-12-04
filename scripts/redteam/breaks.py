"""Red-team: run the upload pipeline (pipeline.analyse, the same engine as 'Your data')
on small synthetic plants that each violate ONE assumption, with a known answer.

Each plant: levers `a` (real cause of the KPI y) and `b` (no effect on y), sometimes more.
Truth is measured by re-simulating with the lever shifted, with the same noise.
Prints, per scenario and seed: lever the twin picks, its predicted cut, and the true cut.
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from causaltwin import pipeline  # noqa: E402

warnings.filterwarnings("ignore")
T = 3000


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sim(kind: str, seed: int, shift: dict | None = None, T: int = T):
    """Return a DataFrame with a, b, y, (extras) and failure. `shift` adds a constant to a
    lever's level (sustained shift intervention), same noise."""
    rng = np.random.default_rng(seed)
    shift = shift or {}
    e = {k: rng.normal(size=T + 50) for k in ("a", "b", "y", "u", "v", "f")}
    sa, sb = shift.get("a", 0.0), shift.get("b", 0.0)
    a = np.zeros(T + 50); b = np.zeros(T + 50); y = np.zeros(T + 50)
    u = np.zeros(T + 50); v = np.zeros(T + 50)
    a[:] = 10; b[:] = 10; y[:] = 50
    for t in range(2, T + 50):
        u[t] = 0.8 * u[t - 1] + e["u"][t]
        if kind == "controller":
            # operator lowers a when y ran hot (closed loop), a still causes y
            a[t] = 10 + sa - 0.6 * (y[t - 1] - 50) + 0.5 * e["a"][t]
        elif kind == "hidden_confounder":
            a[t] = 10 + sa + 0.7 * a[t - 1] - 7 + 1.0 * u[t - 1] + 0.5 * e["a"][t]
        elif kind == "random_walk":
            a[t] = a[t - 1] + 0.3 * e["a"][t] + sa * (t == 2)
        else:
            a[t] = 10 + sa + 0.7 * (a[t - 1] - 10 - sa) + e["a"][t]
        if kind == "random_walk":
            b[t] = b[t - 1] + 0.3 * e["b"][t] + sb * (t == 2)
        else:
            b[t] = 10 + sb + 0.7 * (b[t - 1] - 10 - sb) + e["b"][t]
        if kind in ("same_step", "coarse"):
            drive = 1.5 * (a[t] - 10)            # effect inside one sample
        elif kind == "u_shape":
            drive = 0.6 * (a[t - 1] - 10) ** 2 - 0.6  # best at a = 10 (current mean)
        elif kind == "u_shape_offset":
            drive = 0.6 * (a[t - 1] - 9) ** 2 - 0.6   # best at a = 9: lowering a helps
        elif kind == "hidden_confounder":
            drive = 1.5 * u[t - 1]                 # a does NOTHING; u drives both
        elif kind == "random_walk":
            drive = 0.0                            # a and b both do nothing; y is a random walk too
        else:
            drive = 1.5 * (a[t - 1] - 10)
        if kind == "random_walk":
            y[t] = y[t - 1] + 0.3 * e["y"][t]
        else:
            y[t] = 50 + 0.5 * (y[t - 1] - 50) + drive + e["y"][t]
        v[t] = 2.0 * (b[t - 1] - 10) + e["v"][t]   # vibration, driven by b
    sl = slice(50, None)
    df = pd.DataFrame({"a": a[sl], "b": b[sl], "y": y[sl], "vib": v[sl]})
    if kind == "fail_not_kpi":
        logit = -3 + 1.2 * (df["vib"] - 0)        # failure driven by vibration, not by y
    else:
        logit = -3 + 1.0 * (df["y"] - 50)
    p = sigmoid(logit.to_numpy())
    fu = np.random.default_rng(seed + 999).uniform(size=len(df))
    df["failure"] = (fu < p).astype(int)
    df["_p"] = p
    if kind == "coarse":                            # logged every 10 samples, lag-1 dynamics inside
        df = df.iloc[::10].reset_index(drop=True)
    return df


def true_cut(kind, seed, lever, pct, nominal):
    base = sim(kind, seed)["_p"].mean()
    d = pct / 100 * nominal
    if kind == "random_walk":
        d = d  # level shift applied once at the start (persists in a random walk)
    after = sim(kind, seed, shift={lever: d})["_p"].mean()
    return (base - after) / base


def run(kind, seed, transform=None, drop_failure=False, n=None, missing=0.0):
    df = sim(kind, seed)
    cols = ["a", "b", "y"] + (["vib"] if kind == "fail_not_kpi" else [])
    frame = df[cols + ["failure"]].copy()
    if n:
        frame = frame.iloc[:n].reset_index(drop=True)
    if transform:
        frame = transform(frame)
    if missing:
        rng = np.random.default_rng(seed + 7)
        for c in cols:
            frame.loc[rng.uniform(size=len(frame)) < missing, c] = np.nan
        frame[cols] = frame[cols].interpolate(limit_direction="both")  # what validate.clean_frame does
    if drop_failure:
        frame = frame.drop(columns="failure")
    levers = ["a", "b"]
    r = pipeline.analyse(frame, "y", levers, exogenous=["a", "b"] if kind != "controller" else ["a", "b"])
    best = next((x for x in r["recommendation"] if x["fix"]), None)
    out = {"kind": kind, "seed": seed, "plan": r["plan"]["kind"], "kpi_causes": r["kpi_causes"],
           "structure_ok": r["structure_ok"], "flags": r["checks"]["flags"],
           "pick": best["variable"] if best else None,
           "pct": best["fix"]["pct"] if best else None,
           "pred_cut": round(best["fix"]["rel_reduction"], 3) if best else None,
           "effects": {k: round(v, 3) for k, v in r["total_effects"].items()}}
    if best and kind not in ("coarse",) and not transform:
        nominal = r["units"][best["variable"]]["nominal"]
        out["true_cut"] = round(true_cut(kind, seed, best["variable"], best["fix"]["pct"], nominal), 3)
    return out


if __name__ == "__main__":
    scen = sys.argv[1:] or ["control", "same_step", "coarse", "u_shape", "u_shape_offset", "controller",
                            "hidden_confounder", "random_walk", "fail_not_kpi"]
    res = []
    for k in scen:
        for s in range(5):
            try:
                o = run(k, s)
            except Exception as ex:  # noqa: BLE001
                o = {"kind": k, "seed": s, "error": repr(ex)[:200]}
            print(json.dumps(o), flush=True)
            res.append(o)
