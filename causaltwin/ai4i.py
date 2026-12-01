"""AI4I 2020 Predictive Maintenance (UCI, CC BY 4.0) as a non-temporal "rule twin".

AI4I has no time axis, so lagged discovery does not apply. What it does have is a
documented generating mechanism: each failure mode fires when a physical quantity
crosses a threshold (UCI dataset description):

  HDF  heat dissipation : (process - air temperature) < 8.6 K AND speed < 1380 rpm
  PWF  power            : torque * speed[rad/s] < 3500 W  OR  > 9000 W
  OSF  overstrain       : tool wear * torque > 11000 / 12000 / 13000 min*Nm (L / M / H)
  TWF  tool wear        : tool replaced or fails at a random wear in 200-240 min
  RNF  random           : 0.1% chance, no cause

So the published rules are the ground-truth causal mechanism for failure. CausalTwin
(1) learns each threshold from the data, (2) checks it against the published value,
and (3) uses the learned rules to find the smallest setpoint change that takes an
at-risk machine out of every failure region.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLS = {
    "Air temperature [K]": "air_temp", "Process temperature [K]": "proc_temp",
    "Rotational speed [rpm]": "speed", "Torque [Nm]": "torque", "Tool wear [min]": "wear",
    "Machine failure": "failure", "Type": "type",
}
PUBLISHED = {"hdf_dT": 8.6, "hdf_speed": 1380.0, "pwf_low": 3500.0, "pwf_high": 9000.0,
             "osf_L": 11000.0, "osf_M": 12000.0, "osf_H": 13000.0, "twf_low": 200.0}
EXPECTED_COUNTS = {"rows": 10000, "failure": 339, "TWF": 46, "HDF": 115, "PWF": 95,
                   "OSF": 98, "RNF": 19}


def load(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig").rename(columns=COLS)
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dT"] = df["proc_temp"] - df["air_temp"]
    df["power"] = df["torque"] * df["speed"] * 2 * np.pi / 60.0
    df["strain"] = df["wear"] * df["torque"]
    return df


def check_counts(df: pd.DataFrame) -> dict:
    got = {"rows": len(df), "failure": int(df["failure"].sum())}
    for m in ("TWF", "HDF", "PWF", "OSF", "RNF"):
        got[m] = int(df[m].sum())
    return {"expected": EXPECTED_COUNTS, "got": got, "ok": got == EXPECTED_COUNTS}


# ------------------------------------------------------------------ learning thresholds
def _f1(pred: np.ndarray, y: np.ndarray) -> float:
    tp = np.sum(pred & y)
    fp = np.sum(pred & ~y)
    fn = np.sum(~pred & y)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _sweep(x: np.ndarray, y: np.ndarray, side: str):
    """F1 of rule (x > t) or (x < t) for every midpoint t between distinct values.

    Returns candidate thresholds, tp and fp counts (vectorised with cumulative sums)."""
    u = np.unique(x)
    t = (u[:-1] + u[1:]) / 2
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    k = np.searchsorted(xs, t, side="right")           # number of points <= t
    pos_le = np.concatenate([[0], np.cumsum(ys)])[k]
    n_le = k
    if side == "upper":                                   # predict x > t
        tp = ys.sum() - pos_le
        fp = (len(xs) - n_le) - tp
    else:                                                 # predict x < t
        tp = pos_le
        fp = n_le - tp
    return t, tp, fp


def _pick(t, f1):
    """Best F1; among ties take the middle of the tied threshold range (max margin)."""
    best = f1.max()
    tied = t[np.isclose(f1, best)]
    return float((tied.min() + tied.max()) / 2), float(best)


def best_upper(x, y):
    t, tp, fp = _sweep(x, y, "upper")
    f1 = 2 * tp / np.maximum(2 * tp + fp + (y.sum() - tp), 1)
    th, f = _pick(t, f1)
    return {"threshold": th, "f1": f}


def best_lower(x, y):
    t, tp, fp = _sweep(x, y, "lower")
    f1 = 2 * tp / np.maximum(2 * tp + fp + (y.sum() - tp), 1)
    th, f = _pick(t, f1)
    return {"threshold": th, "f1": f}


def best_band(x, y):
    """Thresholds (lo, hi) maximising F1 of the rule x < lo OR x > hi.
    Positives below the median are explained by lo, above by hi; each side is a 1-D
    sweep, then the pair is scored jointly."""
    med = np.median(x)
    lo = best_lower(x, y & (x < med))["threshold"]
    hi = best_upper(x, y & (x >= med))["threshold"]
    return {"low": lo, "high": hi, "f1": _f1((x < lo) | (x > hi), y)}


def best_and_lower(x1, x2, y):
    """Thresholds (a, b) maximising F1 of the rule x1 < a AND x2 < b."""
    u1 = np.unique(x1)
    cand_a = (u1[:-1] + u1[1:]) / 2
    best = (None, None, -1.0)
    for a in cand_a:
        m = x1 < a
        if not np.any(m & y):
            continue
        t, tp, fp = _sweep(np.where(m, x2, np.inf), y, "lower")
        f1 = 2 * tp / np.maximum(2 * tp + fp + (y.sum() - tp), 1)
        if f1.max() > best[2] + 1e-12:
            b, f = _pick(t[np.isfinite(t)], f1[np.isfinite(t)])
            best = (float(a), b, f)
    # max-margin on a: middle of the a-range that keeps the best F1 at b
    a_ok = [a for a in cand_a
            if np.isclose(_f1((x1 < a) & (x2 < best[1]), y), best[2])]
    a_mid = (min(a_ok) + max(a_ok)) / 2 if a_ok else best[0]
    return {"a": float(a_mid), "b": best[1], "f1": best[2]}


def learn_rules(df: pd.DataFrame) -> dict:
    """Learn each failure mode's threshold from data, using its mode label."""
    y = {m: df[m].to_numpy().astype(bool) for m in ("HDF", "PWF", "OSF", "TWF")}
    hdf = best_and_lower(df["dT"].to_numpy(), df["speed"].to_numpy(), y["HDF"])
    pwf = best_band(df["power"].to_numpy(), y["PWF"])
    osf = {t: best_upper(df.loc[df.type == t, "strain"].to_numpy(),
                         y["OSF"][(df.type == t).to_numpy()]) for t in ("L", "M", "H")}
    twf = best_upper(df["wear"].to_numpy(), y["TWF"])
    learned = {"hdf_dT": hdf["a"], "hdf_speed": hdf["b"], "pwf_low": pwf["low"],
               "pwf_high": pwf["high"], "osf_L": osf["L"]["threshold"],
               "osf_M": osf["M"]["threshold"], "osf_H": osf["H"]["threshold"],
               "twf_low": twf["threshold"]}
    f1 = {"HDF": hdf["f1"], "PWF": pwf["f1"], "OSF_L": osf["L"]["f1"], "OSF_M": osf["M"]["f1"],
          "OSF_H": osf["H"]["f1"], "TWF": twf["f1"]}
    return {"learned": learned, "f1": f1}


def compare(learned: dict) -> list[dict]:
    rows = []
    for k, pub in PUBLISHED.items():
        lv = learned[k]
        rows.append({"rule": k, "published": pub, "learned": round(lv, 2),
                     "error_pct": round(100 * (lv - pub) / pub, 2)})
    return rows


# ------------------------------------------------------------------ rule twin + fixes
def fires(dT, speed, torque, wear, mtype, r: dict) -> dict:
    """Which failure regions a machine state is in, under rule set r."""
    power = torque * speed * 2 * np.pi / 60.0
    osf_t = np.select([mtype == "L", mtype == "M"], [r["osf_L"], r["osf_M"]], r["osf_H"])
    return {"HDF": (dT < r["hdf_dT"]) & (speed < r["hdf_speed"]),
            "PWF": (power < r["pwf_low"]) | (power > r["pwf_high"]),
            "OSF": wear * torque > osf_t}


def smallest_fix(row: pd.Series, r: dict, max_pct: int = 30, margin: float = 0.01) -> dict:
    """Smallest change of speed / torque (and optionally a tool change) that leaves
    every deterministic failure region, with a small safety margin.

    Cost = |speed %| + |torque %|; a tool change is allowed and reported separately.
    Temperatures are not actionable.
    """
    g = np.arange(-max_pct, max_pct + 1, dtype=float)
    S, T = np.meshgrid(g, g, indexing="ij")
    sp = row["speed"] * (1 + S / 100)
    tq = row["torque"] * (1 + T / 100)
    cost = np.abs(S) + np.abs(T)
    m = {k: v * (1 + margin) if k in ("hdf_dT", "hdf_speed", "pwf_low") else
         (v * (1 - margin) if k in ("pwf_high", "osf_L", "osf_M", "osf_H") else v)
         for k, v in r.items()}
    out = {}
    for tool_change in (False, True):
        wear = 0.0 if tool_change else row["wear"]
        f = fires(row["dT"], sp, tq, wear, row["type"], m)
        ok = ~(f["HDF"] | f["PWF"] | f["OSF"])
        if not ok.any():
            out[tool_change] = None
            continue
        i = np.unravel_index(np.argmin(np.where(ok, cost, np.inf)), cost.shape)
        out[tool_change] = {"speed_pct": float(S[i]), "torque_pct": float(T[i]),
                            "cost": float(cost[i])}
    return {"no_tool_change": out[False], "with_tool_change": out[True]}


def fix_table(df: pd.DataFrame, r: dict, max_pct: int = 30) -> pd.DataFrame:
    """Smallest fix for every machine that sits in a deterministic failure region."""
    f = fires(df["dT"].to_numpy(), df["speed"].to_numpy(), df["torque"].to_numpy(),
              df["wear"].to_numpy(), df["type"].to_numpy(), r)
    at_risk = f["HDF"] | f["PWF"] | f["OSF"]
    rows = []
    for idx in np.flatnonzero(at_risk):
        row = df.iloc[idx]
        fx = smallest_fix(row, r, max_pct)
        modes = [k for k in ("HDF", "PWF", "OSF") if f[k][idx]]
        a, b = fx["no_tool_change"], fx["with_tool_change"]
        rows.append({"UDI": int(row.get("UDI", idx)), "type": row["type"], "modes": "+".join(modes),
                     "speed": row["speed"], "torque": row["torque"], "wear": row["wear"],
                     "power_W": round(row["power"]), "dT": round(row["dT"], 2),
                     "fix_speed_pct": a["speed_pct"] if a else None,
                     "fix_torque_pct": a["torque_pct"] if a else None,
                     "fix_cost": a["cost"] if a else None,
                     "toolchange_speed_pct": b["speed_pct"] if b else None,
                     "toolchange_torque_pct": b["torque_pct"] if b else None,
                     "actual_failure": int(row["failure"])})
    return pd.DataFrame(rows)


def verify_fixes(df: pd.DataFrame, fixes: pd.DataFrame) -> dict:
    """Apply each learned-rule fix and test it against the PUBLISHED rules."""
    sub = df.set_index("UDI").loc[fixes["UDI"]] if "UDI" in df else df.iloc[fixes["UDI"]]
    res = {"n": int(len(fixes))}
    for label, sc, tc, tool in (("no_tool_change", "fix_speed_pct", "fix_torque_pct", False),
                                ("with_tool_change", "toolchange_speed_pct",
                                 "toolchange_torque_pct", True)):
        has = fixes[sc].notna().to_numpy()
        sp = sub["speed"].to_numpy() * (1 + fixes[sc].fillna(0).to_numpy() / 100)
        tq = sub["torque"].to_numpy() * (1 + fixes[tc].fillna(0).to_numpy() / 100)
        wr = np.zeros(len(sub)) if tool else sub["wear"].to_numpy()
        f = fires(sub["dT"].to_numpy(), sp, tq, wr, sub["type"].to_numpy(), PUBLISHED)
        still = (f["HDF"] | f["PWF"] | f["OSF"])
        res[label] = {"fix_found": int(has.sum()),
                      "fixed_under_published_rules": int((has & ~still).sum())}
    return res


def correlation_vs_mechanism(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation says 'torque up = failure up'. The mechanism says it depends:
    low-power failures need MORE torque. Count failures by the direction that fixes them."""
    rows = []
    for col in ("air_temp", "proc_temp", "speed", "torque", "wear"):
        rows.append({"variable": col, "corr_with_failure": float(df[col].corr(df["failure"]))})
    return pd.DataFrame(rows)


def naive_policy(df: pd.DataFrame, fixes: pd.DataFrame, torque_pct: float = -10.0) -> dict:
    """What a correlation-driven rule would do: torque correlates with failure, so
    'reduce torque by 10%' on every at-risk machine. Scored on the PUBLISHED rules."""
    sub = df.set_index("UDI").loc[fixes["UDI"]]
    f0 = fires(sub["dT"].to_numpy(), sub["speed"].to_numpy(), sub["torque"].to_numpy(),
               sub["wear"].to_numpy(), sub["type"].to_numpy(), PUBLISHED)
    f1 = fires(sub["dT"].to_numpy(), sub["speed"].to_numpy(),
               sub["torque"].to_numpy() * (1 + torque_pct / 100), sub["wear"].to_numpy(),
               sub["type"].to_numpy(), PUBLISHED)
    before = f0["HDF"] | f0["PWF"] | f0["OSF"]
    after = f1["HDF"] | f1["PWF"] | f1["OSF"]
    low_power = sub["power"].to_numpy() < PUBLISHED["pwf_low"]
    return {"policy": f"torque {torque_pct:+.0f}% on every at-risk machine",
            "at_risk": int(before.sum()), "fixed": int((before & ~after).sum()),
            "still_failing": int(after.sum()),
            "low_power_machines": int(low_power.sum()),
            "low_power_fixed": int((low_power & ~after).sum())}


def sentence(row: dict) -> str:
    parts = []
    if row["fix_speed_pct"]:
        parts.append(f"{'raising' if row['fix_speed_pct'] > 0 else 'reducing'} rotational speed by "
                     f"{abs(row['fix_speed_pct']):.0f}%")
    if row["fix_torque_pct"]:
        parts.append(f"{'raising' if row['fix_torque_pct'] > 0 else 'reducing'} torque by "
                     f"{abs(row['fix_torque_pct']):.0f}%")
    if not parts:
        return f"Machine {row['UDI']}: no speed/torque change within ±30% clears every failure rule."
    return (f"Machine {row['UDI']} ({row['modes']} risk): {' and '.join(parts)} takes it out of "
            f"every failure region.")
