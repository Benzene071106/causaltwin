"""Nonlinear twin option: each equation may bend, but only where the data says it does.

For every variable with discovered parents, two fits are compared:
  linear     y = b0 + sum b * x_parent
  polynomial y = b0 + sum (b1 x + b2 x^2 + b3 x^3)   per parent term
A nested F-test decides per equation. Only equations where the curved form is clearly
better (p < `alpha`) become nonlinear; the rest stay linear. That is the twist: the twin
says WHERE the plant bends (for example "the bearing-stress equation saturates"),
instead of making the whole model a black box.

What-if answers come from a counterfactual rollout instead of a closed-form effect:
keep each equation's observed residual (abduction), shift the lever (action) and
re-run all equations through time (prediction). For a purely linear twin this gives
the same answer as twin.what_if; for a bent equation the effect depends on where the
plant is operating, which the linear twin cannot show. Rollouts are vectorised over
several candidate changes at once, so a smallest-fix search stays interactive.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import twin


@dataclass
class Equation:
    target: str
    parents: list[tuple[str, int]]
    degree: int                 # 1 = linear, 3 = cubic
    coef: np.ndarray            # [b0, then degree coefficients per parent term]
    f_pvalue: float             # nested F-test: cubic vs linear
    gain: float                 # relative drop in residual variance from bending


@dataclass
class NLTwin:
    names: list[str]
    equations: dict[str, Equation] = field(default_factory=dict)
    max_lag: int = 1

    def bent(self) -> list[str]:
        return [t for t, e in self.equations.items() if e.degree > 1]


def _design(X: np.ndarray, idx: dict, parents, L: int, degree: int) -> np.ndarray:
    cols = [np.ones(len(X) - L)]
    for s, lag in parents:
        x = X[L - lag: len(X) - lag, idx[s]]
        for d in range(1, degree + 1):
            cols.append(x ** d)
    return np.column_stack(cols)


def fit(df: pd.DataFrame, edges, alpha: float = 1e-3, degree: int = 3) -> NLTwin:
    names = list(df.columns)
    idx = {v: i for i, v in enumerate(names)}
    X = df.to_numpy(dtype=float)
    L = max([lag for *_, lag in edges], default=1)
    m = NLTwin(names, {}, L)
    for tgt in names:
        par = [(s, lag) for s, t, lag in edges if t == tgt]
        if not par:
            continue
        y = X[L:, idx[tgt]]
        Z1, Zk = _design(X, idx, par, L, 1), _design(X, idx, par, L, degree)
        b1, *_ = np.linalg.lstsq(Z1, y, rcond=None)
        bk, *_ = np.linalg.lstsq(Zk, y, rcond=None)
        r1, rk = y - Z1 @ b1, y - Zk @ bk
        rss1, rssk = float(r1 @ r1), float(rk @ rk)
        df1, df2 = Zk.shape[1] - Z1.shape[1], len(y) - Zk.shape[1]
        F = ((rss1 - rssk) / df1) / (rssk / df2) if rssk > 0 else 0.0
        p = float(stats.f.sf(F, df1, df2))
        use = p < alpha
        m.equations[tgt] = Equation(tgt, par, degree if use else 1, bk if use else b1, p,
                                    1 - rssk / rss1 if rss1 > 0 else 0.0)
    return m


def _predict(eq: Equation, X: np.ndarray, idx: dict, t: int) -> np.ndarray:
    """Prediction of eq.target at time t for a batch X of shape (B, T, n)."""
    out = np.full(X.shape[0], eq.coef[0])
    k = 1
    for s, lag in eq.parents:
        x = X[:, t - lag, idx[s]]
        for d in range(1, eq.degree + 1):
            out = out + eq.coef[k] * x ** d
            k += 1
    return out


def rollout(m: NLTwin, df: pd.DataFrame, shifts_batch: list[dict[str, float]]) -> np.ndarray:
    """Counterfactual paths for a batch of shift interventions (model units).
    Returns an array (B, T, n). Shifted variables that have their own equation get the
    shift added as an intercept change scaled so their mean moves by the shift, exactly
    as the simulator applies a setpoint change."""
    names = m.names
    idx = {v: i for i, v in enumerate(names)}
    X0 = df[names].to_numpy(dtype=float)
    T, L = len(X0), m.max_lag
    B = len(shifts_batch)
    # abduction: each equation's observed residual
    resid = np.zeros_like(X0)
    for tgt, eq in m.equations.items():
        resid[L:, idx[tgt]] = X0[L:, idx[tgt]] - _design(X0, idx, eq.parents, L, eq.degree) @ eq.coef
    X = np.repeat(X0[None, :, :], B, axis=0)
    # exogenous (no equation): shift the level directly
    for b, sh in enumerate(shifts_batch):
        for v, d in sh.items():
            if v not in m.equations:
                X[b, :, idx[v]] += d
    own = {}
    for v in {v for sh in shifts_batch for v in sh if v in m.equations}:
        eq = m.equations[v]
        self_c = sum(eq.coef[1 + i * eq.degree] for i, (s, lag) in enumerate(eq.parents) if s == v)
        own[v] = np.array([sh.get(v, 0.0) for sh in shifts_batch]) * (1.0 - self_c)
    order = [t for t in names if t in m.equations]
    for t in range(L, T):
        for tgt in order:
            val = _predict(m.equations[tgt], X, idx, t) + resid[t, idx[tgt]]
            if tgt in own:
                val = val + own[tgt]
            X[:, t, idx[tgt]] = val
    return X


def what_if_batch(m: NLTwin, fm: twin.FailureModel, df: pd.DataFrame, kpi: str,
                  shifts_batch: list[dict[str, float]]) -> list[dict]:
    X = rollout(m, df, [{}] + list(shifts_batch))
    k = m.names.index(kpi)
    L = m.max_lag
    p = [float(fm.prob(X[b, L:, k]).mean()) for b in range(X.shape[0])]
    p0 = p[0]
    return [{"shifts": sh, "p_fail_before": p0, "p_fail_after": pb,
             "rel_reduction": (p0 - pb) / p0 if p0 else 0.0}
            for sh, pb in zip(shifts_batch, p[1:])]


def smallest_fix(m: NLTwin, fm: twin.FailureModel, df: pd.DataFrame, kpi: str, levers: list[str],
                 units: dict, target: float = 0.5, max_pct: float = 30.0, step: float = 0.5) -> list[dict]:
    """Same contract as twin.smallest_fix, answered by rollouts: one batched rollout per
    lever over the whole grid in both directions."""
    grid = np.arange(step, max_pct + 1e-9, step)
    out = []
    for v in levers:
        cands = [(s * p) for p in grid for s in (-1, 1)]
        res = what_if_batch(m, fm, df, kpi, [{v: twin.to_model_delta(v, c, units)} for c in cands])
        best = None
        for c, r in zip(cands, res):
            if r["rel_reduction"] >= target:
                best = {"pct": float(c), **{k: r[k] for k in ("p_fail_before", "p_fail_after", "rel_reduction")}}
                break
        out.append({"variable": v, "fix": best,
                    "rel_reduction_at_max_change": max(r["rel_reduction"] for r in res[-2:]),
                    "max_pct": max_pct})
    out.sort(key=lambda r: abs(r["fix"]["pct"]) if r["fix"] else np.inf)
    return out


def bend_sentence(m: NLTwin, min_gain: float = 0.0) -> str:
    b = [e for e in m.equations.values() if e.degree > 1 and e.gain >= min_gain]
    if not b:
        return "Every equation is straight: the linear twin is enough here."
    parts = [f"{e.target.replace('_', ' ')} ({100 * e.gain:.1f}% less unexplained variation when curved)"
             for e in sorted(b, key=lambda e: -e.gain)]
    return "The plant bends in: " + "; ".join(parts) + ". Only these equations are curved in the twin."
