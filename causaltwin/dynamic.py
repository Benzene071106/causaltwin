"""Sliding-window causal discovery: how the causal graph changes over time."""
from __future__ import annotations

import pandas as pd

from .discovery import run_pcmci


def sliding_windows(df: pd.DataFrame, window: int = 600, step: int = 200,
                    tau_max: int = 3, alpha: float = 0.01,
                    exogenous: list[str] | None = None) -> list[dict]:
    out = []
    for start in range(0, len(df) - window + 1, step):
        seg = df.iloc[start:start + window]
        res = run_pcmci(seg, tau_max=tau_max, alpha=alpha, exogenous=exogenous)
        out.append({"t_start": start, "t_end": start + window,
                    "edges": [e for e in res["edges"] if not e["self_lag"]]})
    return out


def persistent_edges(windows: list[dict], min_run: int = 2) -> list[set]:
    """Per window, edges also present in a neighbouring window (drops one-off flickers)."""
    keys = [{(e["source"], e["target"], e["lag"]) for e in w["edges"]} for w in windows]
    out = []
    for i, k in enumerate(keys):
        nb = set()
        if i > 0:
            nb |= keys[i - 1]
        if i + 1 < len(keys):
            nb |= keys[i + 1]
        out.append(k & nb if min_run >= 2 else k)
    return out


def edge_strength_table(windows: list[dict]) -> pd.DataFrame:
    """Long table: window midpoint x edge -> partial correlation (0 if absent)."""
    allk = sorted({(e["source"], e["target"], e["lag"]) for w in windows for e in w["edges"]})
    rows = []
    for w in windows:
        m = {(e["source"], e["target"], e["lag"]): e["partial_corr"] for e in w["edges"]}
        mid = (w["t_start"] + w["t_end"]) // 2
        for k in allk:
            rows.append({"t_mid": mid, "edge": f"{k[0]} -> {k[1]} (lag {k[2]})",
                         "source": k[0], "target": k[1], "lag": k[2],
                         "partial_corr": m.get(k, 0.0), "present": k in m})
    return pd.DataFrame(rows)
