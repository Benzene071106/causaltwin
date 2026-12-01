"""Explaining ONE failure after the fact, with counterfactuals on the fitted twin.

Pearl's three steps, on the linear structural causal model:
  1. Abduction  - recover each variable's noise at every time step from the data
                  (the residual of its own equation).
  2. Action     - change the equations: shift a setpoint from some time on, or remove
                  the recent surprises ("shocks") of one variable.
  3. Prediction - replay the same noise through the changed equations.

For the failure itself: failure happened because a uniform draw u fell below
p = P(failure | KPI). Given that it happened, u is uniform on [0, p_obs], so the
probability that it would NOT have happened with the counterfactual KPI is
(p_obs - p_cf) / p_obs (0 if the change makes things worse).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import twin


class Replay:
    def __init__(self, scm: twin.SCM, df: pd.DataFrame):
        self.scm, self.names = scm, scm.names
        self.idx = {v: i for i, v in enumerate(self.names)}
        self.X = df[self.names].to_numpy().astype(float)
        self.L = max([lag for (_, _, lag) in scm.coefs], default=1)
        self.by_target = {j: [] for j in range(len(self.names))}
        for (s, t, lag), c in scm.coefs.items():
            self.by_target[self.idx[t]].append((self.idx[s], lag, c))
        self.E = self._residuals()

    def _pred(self, X, t, j):
        return self.scm.intercepts[j] + sum(c * X[t - lag, s] for s, lag, c in self.by_target[j])

    def _residuals(self):
        E = np.zeros_like(self.X)
        for t in range(self.L, len(self.X)):
            for j in range(len(self.names)):
                E[t, j] = self.X[t, j] - self._pred(self.X, t, j)
        return E

    def run(self, t_from: int, t_to: int, shift: dict[str, float] | None = None,
            zero_shocks: str | None = None) -> np.ndarray:
        """Replay t_from..t_to with the abducted noise, applying the action from t_from."""
        X = self.X.copy()
        shift = shift or {}
        z = self.idx.get(zero_shocks) if zero_shocks else None
        for t in range(max(t_from, self.L), t_to + 1):
            for j in range(len(self.names)):
                e = 0.0 if j == z else self.E[t, j]
                x = self._pred(X, t, j) + e
                v = self.names[j]
                if v in shift:
                    self_coef = sum(c for s, lag, c in self.by_target[j] if s == j)
                    x += shift[v] * (1.0 - self_coef)
                X[t, j] = x
        return X


def p_avoided(fm: twin.FailureModel, kpi_obs: float, kpi_cf: float) -> float:
    p_obs, p_cf = float(fm.prob(kpi_obs)), float(fm.prob(kpi_cf))
    return max(0.0, (p_obs - p_cf) / p_obs) if p_obs > 0 else 0.0


def explain_failure(rp: Replay, fm: twin.FailureModel, kpi: str, t_star: int,
                    candidates: list[str], units: dict, horizon: int = 20,
                    pct: float = 10.0, t_offset: int = 0) -> dict:
    """Why did the failure at t_star happen, and which earlier change would have avoided it?"""
    k = rp.idx[kpi]
    kpi_obs = rp.X[t_star, k]
    start = t_star - horizon
    # 1) which variable's recent surprises pushed the KPI up?
    shocks = []
    for v in rp.names:
        if v == kpi:
            continue
        cf = rp.run(start, t_star, zero_shocks=v)[t_star, k]
        shocks.append({"variable": v, "kpi_contribution": float(kpi_obs - cf)})
    shocks.sort(key=lambda r: -r["kpi_contribution"])
    # 2) which setpoint change, made `horizon` steps earlier, would have avoided it?
    actions = []
    for v in candidates:
        eff = twin.total_effect(rp.scm, v, kpi)
        sign = -1.0 if eff > 0 else 1.0
        d = twin.to_model_delta(v, sign * pct, units)
        cf = rp.run(start, t_star, shift={v: d})[t_star, k]
        actions.append({"variable": v, "pct": sign * pct, "kpi_cf": float(cf),
                        "p_avoided": p_avoided(fm, kpi_obs, cf)})
    actions.sort(key=lambda r: -r["p_avoided"])
    return {"t": int(t_star) + t_offset, "kpi": float(kpi_obs), "p_fail": float(fm.prob(kpi_obs)),
            "horizon": horizon, "shocks": shocks, "actions": actions}


def sentence(ex: dict, kpi: str) -> str:
    top = ex["shocks"][0]
    a = ex["actions"][0]
    verb = "lower" if a["pct"] < 0 else "higher"
    if a["p_avoided"] < 0.05:
        return (f"The failure at t = {ex['t']} was driven mostly by unusual "
                f"{top['variable'].replace('_', ' ')} in the {ex['horizon']} steps before it "
                f"(+{top['kpi_contribution']:.2f} on {kpi.replace('_', ' ')}). It was too severe "
                f"for any single {abs(a['pct']):.0f}% setpoint change to have avoided it.")
    return (f"The failure at t = {ex['t']} was driven mostly by unusual "
            f"{top['variable'].replace('_', ' ')} in the {ex['horizon']} steps before it "
            f"(+{top['kpi_contribution']:.2f} on {kpi.replace('_', ' ')}). Had "
            f"{a['variable'].replace('_', ' ')} been {abs(a['pct']):.0f}% {verb} from "
            f"t = {ex['t'] - ex['horizon']}, the failure would have been avoided with "
            f"probability {100 * a['p_avoided']:.0f}%.")
