"""Structure checks: test the assumptions the linear lagged twin relies on, before its
answer (and its 90% range) is trusted.

The 90% range from `twin.effect_interval` only covers sampling noise: it refits the SAME
structure on resampled data. If the structure is wrong, the range can be tight and still
miss the truth (red-team, 4 Dec: a closed-loop plant promised 52%, delivered 21%, range
50-53%). These checks look for the four ways the structure most often breaks:

  feedback     The lever reacts to the plant (an operator or a controller lowers it
               when the KPI runs hot). A twin that treats the lever as set from outside
               predicts the open-loop effect, which a plant with the controller still on
               never gets. FIX: add the feedback links and predict the closed-loop effect
               (`closed_loop_effect`), i.e. the effect of moving the controller's target.
  curvature    The lever's effect on the KPI is curved (an optimum, saturation). A straight
               line extrapolates past the bend. FIX: cap moves to the range the lever covered
               in the data and at the turning point (`observed_range_cap`), and size the fix
               with the more cautious of a quadratic model and the straight line
               (`curved_model`, `curved_fix`).
  same_step    Lever and KPI move together within one sample, which a lagged twin cannot
               see: either the effect lands faster than the logging interval, or a hidden
               cause drives both. DETECTION ONLY: the twin cannot tell which, so "no lever
               helps" becomes "cannot tell at this logging rate".
  hidden_cause A hidden common cause can never be ruled out from logs. QUANTIFIED ONLY:
               the robustness value (Cinelli & Hazlett 2020) says how much of the leftover
               variation of both lever and KPI a hidden cause would need to explain to
               erase the link.

Every check is a plain OLS test on the same lagged data, so it runs live in milliseconds.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import twin

ALPHA = 0.01


def _lagmat(X: np.ndarray, cols: list[int], lags: range, L: int) -> np.ndarray:
    return np.column_stack([X[L - lag: len(X) - lag, c] for c in cols for lag in lags])


# ---------------------------------------------------------------- feedback (closed loop)
def descendants(edges, source: str) -> set[str]:
    """Variables the source reaches through the discovered graph (itself excluded)."""
    seen, todo = set(), [source]
    while todo:
        u = todo.pop()
        for s, t, _ in edges:
            if s == u and t != source and t not in seen:
                seen.add(t)
                todo.append(t)
    return seen


def feedback_check(df: pd.DataFrame, lever: str, exogenous: list[str] | None = None,
                   tau_max: int = 3, alpha: float = ALPHA, edges=None) -> dict:
    """Does the lever react to what it causes? (a closed loop)

    Regress lever_t on its own lags and on the lags of the variables it reaches in the
    discovered graph (`edges`; all variables not set from outside when no graph is given).
    A joint F-test p < alpha means the lever follows its own consequences: a controller,
    an operator habit, or a hidden cause behind both. Returns the individually significant
    (source, lever, lag) links to add to the twin."""
    names = list(df.columns)
    exo = set(exogenous or [])
    X = df.to_numpy(dtype=float)
    L = tau_max
    i = names.index(lever)
    pool = descendants(edges, lever) if edges is not None else {v for v in names if v not in exo}
    others = [j for j, v in enumerate(names) if v != lever and v in pool]
    y = X[L:, i]
    own = _lagmat(X, [i], range(1, L + 1), L)
    if not others:
        return {"lever": lever, "feedback": False, "p_value": 1.0, "links": []}
    Z = _lagmat(X, others, range(1, L + 1), L)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = sm.OLS(y, sm.add_constant(np.column_stack([own, Z]))).fit()
        restricted = sm.OLS(y, sm.add_constant(own)).fit()
        f, p, _ = full.compare_f_test(restricted)
    r2 = float((restricted.ssr - full.ssr) / restricted.ssr)
    links = []
    if p < alpha:
        pv = full.pvalues[1 + L:]
        k = 0
        for j in others:
            for lag in range(1, L + 1):
                if pv[k] < alpha:
                    links.append((names[j], lever, lag))
                k += 1
    return {"lever": lever, "feedback": bool(p < alpha and links), "p_value": float(p), "links": links,
            "partial_r2": r2}


def closed_loop_effect(scm: twin.SCM, lever: str, kpi: str) -> float:
    """Long-run KPI change per unit move of the lever's TARGET, with every feedback loop
    (controller, operator habit) still acting.

    The move is a shift of the lever equation's intercept, scaled by (1 - own memory) so
    that, with no feedback, it equals `twin.total_effect` (a sustained level shift). With
    feedback the lever only partly follows its target, and the KPI change is
    [(I - A)^-1]_{kpi, lever} * (1 - A_{lever, lever})."""
    i, k = scm.names.index(lever), scm.names.index(kpi)
    M = np.linalg.inv(np.eye(len(scm.names)) - scm.A)
    return float(M[k, i] * (1.0 - scm.A[i, i]))


# ---------------------------------------------------------------- curvature
def curvature_check(df: pd.DataFrame, lever: str, kpi: str, tau_max: int = 3,
                    alpha: float = ALPHA) -> dict:
    """Is the lever's effect on the KPI curved? Regress KPI_t on the KPI's own lags and
    on the lever's lags, then add the SQUARED lever lags; a joint F-test p < alpha on the
    squares means a straight line misdescribes the effect. When the curve has a turning
    point, `vertex` is the lever level where the effect turns (in data units)."""
    X = df[[lever, kpi]].to_numpy(dtype=float)
    L = tau_max
    mu = X[:, 0].mean()
    y = X[L:, 1]
    own = _lagmat(X, [1], range(1, L + 1), L)
    lin = _lagmat(X, [0], range(1, L + 1), L) - mu
    sq = lin ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        restricted = sm.OLS(y, sm.add_constant(np.column_stack([own, lin]))).fit()
        full = sm.OLS(y, sm.add_constant(np.column_stack([own, lin, sq]))).fit()
        _, p, _ = full.compare_f_test(restricted)
    b1 = float(full.params[1 + L: 1 + 2 * L].sum())
    b2 = float(full.params[1 + 2 * L:].sum())
    vertex = float(mu - b1 / (2 * b2)) if abs(b2) > 1e-12 else None
    return {"lever": lever, "curved": bool(p < alpha), "p_value": float(p), "vertex": vertex,
            "convex": b2 > 0}


def observed_range_cap(series: pd.Series, nominal: float, scale: float = 1.0,
                       q: tuple[float, float] = (0.05, 0.95),
                       vertex: float | None = None) -> tuple[float, float]:
    """Largest % moves (down, up) that keep the lever's new average inside the range the
    data covered (5th-95th percentile, in data units), and on the near side of a turning
    point if one was found. Returns (max_down_pct >= 0, max_up_pct >= 0)."""
    m = float(series.mean())
    lo, hi = (float(v) for v in series.quantile(list(q)))
    if vertex is not None:
        if lo < vertex < m:
            lo = vertex
        elif m < vertex < hi:
            hi = vertex
    unit = nominal / scale if nominal else 1.0   # data units per 100%
    unit = abs(unit) / 100.0
    return max(0.0, (m - lo) / unit), max(0.0, (hi - m) / unit)


# ---------------------------------------------------------------- same-step
def same_step_check(df: pd.DataFrame, scm: twin.SCM, edges, lever: str, kpi: str,
                    alpha: float = ALPHA) -> dict:
    """Do the lever and the KPI move together WITHIN one sample, after the twin has
    explained everything it can from the past? Correlate the residuals of their twin
    equations at the same step. Significant -> a same-step effect (logging slower than the
    plant reacts) or a hidden common cause; the lagged twin can see neither."""
    r_lever = residuals(df, edges, lever)
    r_kpi = residuals(df, edges, kpi)
    n = min(len(r_lever), len(r_kpi))
    a, b = r_lever[-n:], r_kpi[-n:]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return {"lever": lever, "same_step": False, "corr": 0.0, "p_value": 1.0}
    r = float(np.corrcoef(a, b)[0, 1])
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r))
    from scipy import stats
    p = float(2 * stats.t.sf(abs(t), n - 2))
    return {"lever": lever, "same_step": bool(p < alpha and abs(r) > 0.1), "corr": r, "p_value": p}


def residuals(df: pd.DataFrame, edges, var: str) -> np.ndarray:
    """Residuals of `var`'s twin equation (OLS on its lagged parents, as in fit_scm)."""
    X = df.to_numpy(dtype=float)
    names = list(df.columns)
    max_lag = max([lag for _, _, lag in edges], default=1)
    par = [(s, lag) for s, t, lag in edges if t == var]
    y = X[max_lag:, names.index(var)]
    if not par:
        return y - y.mean()
    Z = sm.add_constant(np.column_stack([X[max_lag - lag: len(X) - lag, names.index(s)] for s, lag in par]))
    return sm.OLS(y, Z).fit().resid


# ---------------------------------------------------------------- hidden common cause
def robustness_value(df: pd.DataFrame, edges, source: str, target: str) -> float | None:
    """Robustness value (q = 1) of the link source -> target in the twin: the share of the
    leftover variation of BOTH source and target that a hidden common cause would have to
    explain to erase the link (Cinelli & Hazlett 2020). Uses the strongest lag of the link."""
    X = df.to_numpy(dtype=float)
    names = list(df.columns)
    max_lag = max([lag for _, _, lag in edges], default=1)
    par = [(s, lag) for s, t, lag in edges if t == target]
    idx = [k for k, (s, _) in enumerate(par) if s == source]
    if not idx:
        return None
    y = X[max_lag:, names.index(target)]
    Z = sm.add_constant(np.column_stack([X[max_lag - lag: len(X) - lag, names.index(s)] for s, lag in par]))
    fit = sm.OLS(y, Z).fit()
    t = max(abs(float(fit.tvalues[1 + k])) for k in idx)
    f2 = t * t / fit.df_resid
    return float(0.5 * (np.sqrt(f2 * f2 + 4 * f2) - f2))


def path_robustness(df: pd.DataFrame, scm: twin.SCM, edges, lever: str, kpi: str) -> float | None:
    """Weakest link (smallest robustness value) on the lever's strongest causal path."""
    paths = twin.causal_paths(scm, lever, kpi)
    if not paths:
        return None
    nodes = paths[0]["nodes"]
    vals = [robustness_value(df, edges, a, b) for a, b in zip(nodes, nodes[1:])]
    vals = [v for v in vals if v is not None]
    return min(vals) if vals else None


# ---------------------------------------------------------------- one call
def check_all(df: pd.DataFrame, edges, kpi: str, levers: list[str],
              exogenous: list[str] | None = None, tau_max: int = 3) -> dict:
    """Run every check for every lever on the twin fitted from (df, edges).

    Returns per-lever results, the feedback links to add, and `structure_ok`: False when
    any check fires on any lever, in which case the 90% range must not be shown as reliable."""
    scm = twin.fit_scm(df, edges)
    out = {}
    for v in levers:
        fb = feedback_check(df, v, exogenous, tau_max, edges=edges)
        cv = curvature_check(df, v, kpi, tau_max)
        ss = same_step_check(df, scm, edges, v, kpi)
        rv = path_robustness(df, scm, edges, v, kpi)
        out[v] = {"feedback": fb, "curvature": cv, "same_step": ss, "robustness": rv}
    flags = {v: [k for k in ("feedback", "curvature", "same_step")
                 if out[v][k][{"feedback": "feedback", "curvature": "curved", "same_step": "same_step"}[k]]]
             for v in levers}
    return {"levers": out, "flags": flags,
            "feedback_links": sorted({link for v in levers for link in out[v]["feedback"]["links"]}),
            "structure_ok": not any(flags.values())}


def messages(checks: dict, kpi: str, loop_effects: dict | None = None) -> list[dict]:
    """Plain-language findings for the page: one entry per fired check (and the
    hidden-cause robustness for every lever with a causal path)."""
    def n(v):
        return v.replace("_", " ")
    out = []
    for v, r in checks["levers"].items():
        if r["feedback"]["feedback"]:
            src = sorted({n(s) for s, _, _ in r["feedback"]["links"]})
            out.append({"lever": v, "check": "feedback", "tone": "warn",
                        "text": f"{n(v)} follows the plant: its past moves are predicted by {', '.join(src)}. "
                                "That is a controller or operator habit, or a hidden cause driving both. "
                                "The twin now models this loop and predicts the effect of moving the "
                                f"{n(v)} target with the loop still acting"
                                + (f" (effect on {n(kpi)} per unit: {loop_effects[v][1]:+.3g} with the loop, "
                                   f"{loop_effects[v][0]:+.3g} if it were switched off)."
                                   if loop_effects and v in loop_effects else ".")})
        if r["curvature"]["curved"]:
            vx = r["curvature"]["vertex"]
            out.append({"lever": v, "check": "curvature", "tone": "warn",
                        "text": f"The effect of {n(v)} on {n(kpi)} is curved, not a straight line"
                                + (f" (it turns near {vx:.4g})" if vx is not None else "")
                                + ". Moves are capped to the range the data covered and stop at the turn, and the fix "
                                  "for this lever is sized with the more cautious of a curved (quadratic) model and the "
                                  "straight line. In our tests that erred low (it promised less than the plant gave)."})
        if r["same_step"]["same_step"]:
            out.append({"lever": v, "check": "same_step", "tone": "warn",
                        "text": f"{n(v)} and {n(kpi)} move together within one sample (correlation "
                                f"{r['same_step']['corr']:+.2f} after the twin's equations). The twin only sees "
                                "effects that take at least one sample: the logging may be too slow, or a hidden "
                                "cause drives both. Its numbers for this lever are not reliable."})
        rv = r["robustness"]
        if rv is not None:
            out.append({"lever": v, "check": "hidden_cause", "tone": "info",
                        "text": f"Hidden-cause robustness for {n(v)}: an unlogged cause would have to explain "
                                f"{100 * rv:.0f}% of the leftover variation of both {n(v)} and the next "
                                "variable on its path to erase the link. Logs alone cannot rule that out; "
                                "a switchback test can."})
    return out


# ---------------------------------------------------------------- failure driver
def auc(x: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve of score x for 0/1 labels y, direction-free (>= 0.5)."""
    from scipy.stats import rankdata
    y = np.asarray(y, dtype=int)
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(np.asarray(x, dtype=float))
    a = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(max(a, 1 - a))


def failure_driver_check(frame: pd.DataFrame, kpi: str, failure: pd.Series,
                         margin: float = 0.05) -> dict:
    """Does another column tell failures apart better than the chosen KPI?

    The twin models failure ONLY through the KPI (P(failure | KPI)), so if failures follow
    another sensor, every recommendation targets the wrong quantity (red-team, 4 Dec:
    failures driven by vibration, KPI = temperature -> 'Call maintenance' on 5/5 plants,
    never naming the lever that drives vibration). Compares each column's AUC for the
    failure label, at the same step; flags the best other column when it beats the KPI
    by at least `margin`."""
    y = failure.to_numpy()
    scores = {c: auc(frame[c].to_numpy(), y) for c in frame.columns if c != "failure"}
    k = scores[kpi]
    best = max((c for c in scores if c != kpi), key=scores.get, default=None)
    flagged = best is not None and scores[best] >= k + margin
    return {"kpi": kpi, "kpi_auc": k, "best": best, "best_auc": scores.get(best),
            "flagged": bool(flagged), "aucs": scores}


# ---------------------------------------------------------------- curved effect
def curved_model(df: pd.DataFrame, lever: str, kpi: str, tau_max: int = 3) -> dict:
    """Quadratic lagged model of the KPI on the lever, the one `curvature_check` tests:
    KPI_t = c + sum rho_l KPI_{t-l} + sum b1_l x_{t-l} + sum b2_l x_{t-l}^2, x = lever - mean."""
    X = df[[lever, kpi]].to_numpy(dtype=float)
    L = tau_max
    mu = X[:, 0].mean()
    own = _lagmat(X, [1], range(1, L + 1), L)
    lin = _lagmat(X, [0], range(1, L + 1), L) - mu
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.OLS(X[L:, 1], sm.add_constant(np.column_stack([own, lin, lin ** 2]))).fit()
    p = fit.params
    return {"mu": float(mu), "R": float(p[1:1 + L].sum()), "B1": float(p[1 + L:1 + 2 * L].sum()),
            "B2": float(p[1 + 2 * L:].sum()), "x": X[:, 0] - mu}


def curved_kpi_shift(cm: dict, d: float) -> np.ndarray:
    """Long-run KPI change at each step when the lever's level moves by d (data units):
    the straight part B1 d, the bend B2 d^2, and 2 B2 d x (the bend's effect depends on where
    the lever already is), all carried through the KPI's own memory 1 / (1 - R)."""
    return (cm["B1"] * d + cm["B2"] * (2 * cm["x"] * d + d * d)) / (1.0 - cm["R"])


def curved_fix(cm: dict, fm, kpi_series: pd.Series, d_per_pct: float, target: float,
               down: float, up: float, step: float, linear_shift_per_pct: float | None = None) -> dict:
    """Smallest move (in % of the lever's unit, step `step`) whose predicted cut reaches
    `target`, within (down, up), plus the best cut reachable in that range.

    The prediction is the MORE CAUTIOUS of the curved model and the straight-line twin
    (`linear_shift_per_pct`: the twin's KPI shift per 1%): on a real bend the curved model
    stops the overpromise; on a false curvature flag (a linear plant) a spurious bend cannot
    promise more than the twin does (event demo machine 11: curved alone promised 51%, real 34%)."""
    k = kpi_series.to_numpy(dtype=float)
    p0 = float(fm.prob(k).mean())

    def cut(pct):
        p1 = float(fm.prob(k + curved_kpi_shift(cm, pct * d_per_pct)).mean())
        if linear_shift_per_pct is not None:
            p1 = max(p1, float(fm.prob(k + linear_shift_per_pct * pct).mean()))
        return p1, (p0 - p1) / p0 if p0 else 0.0

    best, top = None, (0.0, 0.0)
    for pct in np.arange(step, max(down, up) + 1e-9, step):
        for sign in (-1, 1):
            if pct > (down if sign < 0 else up) + 1e-9:
                continue
            p1, r = cut(sign * pct)
            if r > top[1]:
                top = (float(round(sign * pct, 6)), r)
            if best is None and r >= target:
                best = {"pct": float(round(sign * pct, 6)), "p_fail_before": p0, "p_fail_after": p1,
                        "abs_reduction": p0 - p1, "rel_reduction": r, "model": "curved"}
        if best:
            break
    return {"fix": best, "best_pct": top[0], "best_rel_reduction": top[1]}
