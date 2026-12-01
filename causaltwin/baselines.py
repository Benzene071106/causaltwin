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


def lagged_slope(df: pd.DataFrame, source: str, target: str, lag: int = 1) -> float:
    """Slope of target_t on source_{t-lag}: the sign a dashboard would read off a scatter plot."""
    x, y = df[source].to_numpy()[:-lag], df[target].to_numpy()[lag:]
    return float(np.polyfit(x, y, 1)[0])


def shap_lever_ranking(df: pd.DataFrame, features: list[str], levers: list[str],
                       failure_col: str = "failure", max_lag: int = 3,
                       seed: int = 0) -> list[dict]:
    """The usual predictive-maintenance explanation: an XGBoost failure classifier on
    lagged sensor values, explained with TreeSHAP. Levers are ranked by mean |SHAP|
    summed over their lags; `direction` is +1 when higher values push the predicted
    failure risk up. Offline only (xgboost and shap are not app dependencies)."""
    import shap
    import xgboost as xgb

    cols, mats = [], []
    X = df[features].to_numpy()
    T = len(df)
    for v_i, v in enumerate(features):
        for lag in range(1, max_lag + 1):
            cols.append((v, lag))
            mats.append(X[max_lag - lag: T - lag, v_i])
    Z = np.column_stack(mats)
    y = df[failure_col].to_numpy()[max_lag:]
    model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                              subsample=0.8, random_state=seed, n_jobs=1, verbosity=0)
    model.fit(Z, y)
    sv = shap.TreeExplainer(model).shap_values(Z)
    rows = []
    for lev in levers:
        ix = [i for i, (v, _) in enumerate(cols) if v == lev]
        imp = float(np.abs(sv[:, ix]).mean(axis=0).sum())
        # Direction: does a higher lever value push predicted risk up or down? Lags of a
        # slow setpoint are near-collinear, so the tree can split credit between them with
        # opposite signs; summing SHAP over all its lags gives the lever's net push.
        tot = sv[:, ix].sum(axis=1)
        r = np.corrcoef(Z[:, ix[0]], tot)[0, 1] if np.std(tot) > 0 else 0.0
        rows.append({"lever": lev, "mean_abs_shap": imp, "direction": int(np.sign(r) or 1)})
    return sorted(rows, key=lambda r: -r["mean_abs_shap"])
