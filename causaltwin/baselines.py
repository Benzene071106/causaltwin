"""Naive baselines that a causal method has to beat.

`lagged_correlation_parents` is what a typical dashboard does: flag every
sensor whose past values correlate with the KPI. It cannot tell a cause from a
variable that merely shares a cause with the KPI, so it falls for the decoy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def lagged_correlations(df: pd.DataFrame, target: str, max_lag: int = 3) -> pd.DataFrame:
    rows = []
    y = df[target].to_numpy()
    for col in df.columns:
        if col == target:
            continue
        x = df[col].to_numpy()
        for lag in range(1, max_lag + 1):
            r = np.corrcoef(x[:-lag], y[lag:])[0, 1]
            rows.append({"source": col, "lag": lag, "corr": float(r)})
    return pd.DataFrame(rows)


def lagged_correlation_parents(df: pd.DataFrame, target: str, max_lag: int = 3,
                               threshold: float = 0.3) -> pd.DataFrame:
    """Best lag per source; flag as 'cause' when |corr| >= threshold."""
    lc = lagged_correlations(df, target, max_lag)
    lc["abs_corr"] = lc["corr"].abs()
    best = lc.loc[lc.groupby("source")["abs_corr"].idxmax()].sort_values("abs_corr", ascending=False)
    best["flagged"] = best["abs_corr"] >= threshold
    return best.reset_index(drop=True)


def granger_parents(df: pd.DataFrame, target: str, max_lag: int = 3,
                    alpha: float = 0.01) -> pd.DataFrame:
    """Pairwise Granger causality (statsmodels): source -> target, one pair at a time.

    Pairwise tests do not condition on other variables, so a confounded sensor
    can still look 'Granger-causal'. That is the gap PCMCI closes.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    rows = []
    for col in df.columns:
        if col == target:
            continue
        res = grangercausalitytests(df[[target, col]].to_numpy(), maxlag=max_lag)
        p = min(r[0]["ssr_ftest"][1] for r in res.values())
        rows.append({"source": col, "min_p": float(p), "flagged": bool(p < alpha)})
    return pd.DataFrame(rows).sort_values("min_p").reset_index(drop=True)
