"""Red-team part 3 (4 Dec, after PRs 30-33): cases built to sneak past the new checks.

Each plant has a known truth; the true cut is measured by re-simulating with the lever's
level shifted, same noise. Output: one JSON line per (case, seed).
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


def sig(x):
    return 1 / (1 + np.exp(-x))


def plant(kind: str, seed: int, shift: float = 0.0, T: int = T) -> pd.DataFrame:
    """a = lever that really drives y (unless noted), b = lever that does nothing."""
    rng = np.random.default_rng(seed)
    N = T + 60
    e = rng.normal(size=(N, 6))
    a = np.full(N, 10.0); b = np.full(N, 10.0); y = np.full(N, 50.0); u = np.zeros(N); w = np.zeros(N)
    for t in range(6, N):
        u[t] = 0.98 * u[t - 1] + 0.2 * e[t, 3]              # slow hidden drift
        b[t] = 10 + 0.7 * (b[t - 1] - 10) + e[t, 1]
        tgt = 10 + shift
        if kind == "ctrl_lag4":            # operator reacts to y four samples ago (beyond tau_max=3)
            a[t] = tgt - 0.25 * (y[t - 4] - 50) + 0.5 * e[t, 0]
        elif kind == "ctrl_bangbang":      # deadband controller: cut a by 2 only when y > 52
            a[t] = tgt + 0.7 * (a[t - 1] - tgt) - (2.0 if y[t - 1] > 52 else 0.0) + 0.5 * e[t, 0]
        elif kind == "ctrl_integral":      # integral action: a keeps drifting until y is back
            a[t] = a[t - 1] - 0.15 * (y[t - 1] - (50 + 0 * shift)) + 0.3 * e[t, 0] + (shift if t == 6 else 0)
        elif kind == "ctrl_curved":        # closed loop AND a curved effect (optimum at 9)
            a[t] = tgt - 0.4 * (y[t - 1] - 50) + 0.5 * e[t, 0]
        elif kind == "ctrl_via_alarm":     # operator reacts to w, a symptom of y
            a[t] = tgt - 0.3 * (w[t - 1]) + 0.5 * e[t, 0]
        elif kind == "slow_conf":          # a does nothing; slow hidden u drives a and y with a delay
            a[t] = tgt + 0.7 * (a[t - 1] - tgt) + 2.0 * u[t - 2] + 0.5 * e[t, 0]
        elif kind == "saturation":         # effect flattens: tanh, mean sits in the steep part
            a[t] = tgt + 0.7 * (a[t - 1] - tgt) + e[t, 0]
        else:                              # control
            a[t] = tgt + 0.7 * (a[t - 1] - tgt) + e[t, 0]
        if kind == "ctrl_curved":
            drive = 0.6 * (a[t - 1] - 9) ** 2 - 0.6
        elif kind == "slow_conf":
            drive = 3.0 * u[t - 1]
        elif kind == "saturation":
            drive = 3.0 * np.tanh(0.8 * (a[t - 1] - 10))
        elif kind == "weak_same_step":     # mostly same-step, small residual corr
            drive = 0.25 * (a[t] - 10) + 0.0 * a[t - 1]
        else:
            drive = 1.5 * (a[t - 1] - 10)
        y[t] = 50 + 0.5 * (y[t - 1] - 50) + drive + e[t, 2]
        w[t] = 0.8 * (y[t - 1] - 50) + 0.3 * e[t, 4]
    sl = slice(60, None)
    df = pd.DataFrame({"a": a[sl], "b": b[sl], "y": y[sl], "w": w[sl]})
    p = sig(-3 + (df["y"] - 50))
    df["failure"] = (np.random.default_rng(seed + 999).uniform(size=len(df)) < p).astype(int)
    df["_p"] = p
    return df


def run(kind, seed, exo=("a", "b"), cols=("a", "b", "y"), target=0.5):
    df = plant(kind, seed)
    frame = df[list(cols) + ["failure"]]
    r = pipeline.analyse(frame, "y", ["a", "b"], list(exo) or None, target_rel_reduction=target)
    best = next((x for x in r["recommendation"] if x["fix"]), None)
    out = {"kind": kind, "seed": seed, "plan": r["plan"]["kind"], "ok": r["structure_ok"],
           "flags": {k: v for k, v in r["checks"]["flags"].items() if v},
           "pick": best["variable"] if best else None,
           "pct": round(best["fix"]["pct"], 2) if best else None,
           "pred": round(best["fix"]["rel_reduction"], 3) if best else None,
           "sentence": r["plan_sentence"][:140]}
    if best:
        nominal = r["units"][best["variable"]]["nominal"]
        d = best["fix"]["pct"] / 100 * nominal
        base = df["_p"].mean()
        if best["variable"] == "a":
            after = plant(kind, seed, shift=d)["_p"].mean()
        else:
            after = base                                    # b does nothing in every plant
        out["true"] = round((base - after) / base, 3)
    return out


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["control", "ctrl_lag4", "ctrl_bangbang", "ctrl_integral", "ctrl_curved",
                             "ctrl_via_alarm", "slow_conf", "saturation", "weak_same_step"]
    for k in kinds:
        for s in range(5):
            cols = ("a", "b", "y", "w") if k == "ctrl_via_alarm" else ("a", "b", "y")
            try:
                o = run(k, s, cols=cols)
            except Exception as ex:  # noqa: BLE001
                o = {"kind": k, "seed": s, "error": repr(ex)[:200]}
            print(json.dumps(o), flush=True)
