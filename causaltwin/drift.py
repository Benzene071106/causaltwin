"""Stale-fix alarm: notice when the plant's mechanisms change, say which one, and
re-plan the fix.

Each fitted equation of the twin predicts its variable one step ahead from its lagged
parents. While the plant is unchanged, the standardised prediction errors have mean
square about 1. When a mechanism changes (a degraded coolant, a new link), the errors
of exactly the equations that changed grow, while downstream variables still follow
their own equations. So the alarm also says *where* the plant changed, the same idea
as the Tennessee Eastman root-cause ranking.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .twin import SCM


def standardised_residuals(scm: SCM, df: pd.DataFrame) -> pd.DataFrame:
    """One-step prediction error of every equation that has parents, divided by the
    residual sd it had when the twin was fitted. Rows before the largest lag are NaN."""
    X = df[scm.names].to_numpy()
    idx = {v: i for i, v in enumerate(scm.names)}
    L = max([lag for (_, _, lag) in scm.coefs], default=1)
    out = {}
    for tgt in scm.names:
        par = [(s, lag, c) for (s, t, lag), c in scm.coefs.items() if t == tgt]
        if not par or scm.resid_sd[idx[tgt]] <= 0:
            continue
        pred = np.full(len(X), np.nan)
        pred[L:] = scm.intercepts[idx[tgt]] + sum(
            c * X[L - lag: len(X) - lag, idx[s]] for s, lag, c in par)
        out[tgt] = (X[:, idx[tgt]] - pred) / scm.resid_sd[idx[tgt]]
    return pd.DataFrame(out, index=df.index)


def window_stat(z: pd.DataFrame, window: int = 200, step: int = 25) -> pd.DataFrame:
    """Mean squared standardised error per equation over trailing windows, evaluated
    every `step` rows. Index = position of the window's last row."""
    sq = z.pow(2)
    rows, ends = [], []
    for end in range(window, len(z) + 1, step):
        rows.append(sq.iloc[end - window:end].mean())
        ends.append(end - 1)
    return pd.DataFrame(rows, index=ends)


def first_alarm(stats: pd.DataFrame, threshold: float) -> dict | None:
    """First check where any equation's statistic exceeds `threshold`."""
    over = stats.max(axis=1) > threshold
    if not over.any():
        return None
    pos = int(over.idxmax())
    row = stats.loc[pos]
    return {"t": pos, "equation": str(row.idxmax()), "stat": float(row.max()),
            "ranking": [str(v) for v in row.sort_values(ascending=False).index]}


def kpi_window_stat(kpi: pd.Series, ref: pd.Series, window: int = 200,
                    step: int = 25) -> pd.Series:
    """Baseline monitor a dashboard would use: the KPI's trailing-window mean square
    deviation from its reference mean, relative to its reference variance."""
    z = (kpi - ref.mean()) / ref.std()
    vals, ends = [], []
    for end in range(window, len(z) + 1, step):
        vals.append(float((z.iloc[end - window:end] ** 2).mean()))
        ends.append(end - 1)
    return pd.Series(vals, index=ends)


def cusum(z: pd.DataFrame, k: float = 0.1) -> pd.DataFrame:
    """One-sided CUSUM per equation on the squared standardised errors:
    S_t = max(0, S_{t-1} + z_t^2 - 1 - k). It adds up small, persistent excesses that a
    fixed window averages away, so it catches smaller mechanism changes (stress round 3).
    `k` is the allowance: excess per step below k is treated as noise."""
    sq = (z.pow(2) - 1.0 - k).fillna(0.0).to_numpy()
    S = np.zeros_like(sq)
    for t in range(len(sq)):
        S[t] = np.maximum(0.0, (S[t - 1] if t else 0.0) + sq[t])
    return pd.DataFrame(S, index=z.index, columns=z.columns)
