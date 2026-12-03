"""Check a recommended fix against the plant's own logged history, without the simulator.

Plants already change setpoints: operators move the load, the coolant valve, the speed.
Each logged step change is a small natural experiment. For a lever, this module finds
every logged step change, compares the KPI just after it with the KPI just before it,
and regresses those differences on the size of the step, adjusting for the change in
measured outside drivers (for example ambient temperature) over the same windows:

    dKPI_e = b * dLever_e + g' dCovariates_e + noise

`b` is the lever's effect estimated from logs alone. It is compared with the twin's
total effect (from the causal graph), and turned into a predicted cut for the proposed
fix with the same failure model.

Our twist: the check also says when the logs CANNOT tell. If there are too few logged
moves, the proposed fix is far outside anything the plant has ever done, or the log
estimate is too noisy to distinguish the fix from no effect, the verdict is
"logs cannot tell", and the switchback experiment that would settle it is sized with
causaltwin.experiment, so the engineer gets a next step instead of a shrug.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import experiment, twin


def find_steps(lever: pd.Series, min_jump: float, gap: int) -> list[int]:
    """Positions where the lever's level jumps: the mean of the next `gap` steps
    differs from the mean of the previous `gap` steps by at least `min_jump`.
    Peaks only, at least `gap` apart."""
    x = lever.to_numpy()
    n = len(x)
    if n < 2 * gap + 1:
        return []
    c = np.concatenate([[0.0], np.cumsum(x)])
    pos = np.arange(gap, n - gap)
    d = (c[pos + gap] - c[pos]) / gap - (c[pos] - c[pos - gap]) / gap
    cand = pos[np.abs(d) >= min_jump]
    steps, last = [], -10 ** 9
    for p in cand:
        if p - last < gap:
            if abs(d[p - gap]) > abs(d[steps[-1] - gap]):
                steps[-1] = int(p)
                last = p
            continue
        steps.append(int(p))
        last = p
    return steps


def event_differences(df: pd.DataFrame, lever: str, kpi: str, covariates: list[str],
                      steps: list[int], window: int, settle: int) -> pd.DataFrame:
    """Per logged step: change in lever, KPI and covariates, after (skipping `settle`
    steps for the process to respond) minus before."""
    rows = []
    for p in steps:
        a, b = df.iloc[max(0, p - window):p], df.iloc[p + settle:p + settle + window]
        if len(a) < window // 2 or len(b) < window // 2:
            continue
        rows.append({"t": int(df.index[p]), "d_lever": b[lever].mean() - a[lever].mean(),
                     "d_kpi": b[kpi].mean() - a[kpi].mean(),
                     **{f"d_{c}": b[c].mean() - a[c].mean() for c in covariates}})
    return pd.DataFrame(rows)


def log_effect(ev: pd.DataFrame, covariates: list[str]) -> dict:
    """OLS of KPI change on lever change (+ covariate changes), no intercept: a step of
    zero should change nothing. Returns the effect and its standard error."""
    X = ev[["d_lever"] + [f"d_{c}" for c in covariates]].to_numpy()
    y = ev["d_kpi"].to_numpy()
    n, k = X.shape
    if n <= k + 2:
        return {"effect": np.nan, "se": np.inf, "n_events": int(n)}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (n - k)
    cov = s2 * np.linalg.pinv(X.T @ X)
    return {"effect": float(beta[0]), "se": float(np.sqrt(cov[0, 0])), "n_events": int(n)}


def twin_effect_se(df: pd.DataFrame, edges, lever: str, kpi: str, B: int = 50, block: int = 50,
                   seed: int = 0) -> float:
    """Bootstrap standard error of the twin's total effect (block resampling)."""
    rng = np.random.default_rng(seed)
    n = len(df)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(B):
        ix = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, n - block + 1, nb)])[:n]
        vals.append(twin.total_effect(twin.fit_scm(df.iloc[ix].reset_index(drop=True), edges), lever, kpi))
    return float(np.std(vals, ddof=1))


def check_fix(df: pd.DataFrame, scm: twin.SCM, fm: twin.FailureModel, kpi: str, lever: str,
              pct: float, units: dict, covariates: list[str], window: int = 100, settle: int = 20,
              min_events: int = 8, min_jump_sd: float = 1.0, z: float = 1.96,
              twin_se: float = 0.0) -> dict:
    """Verdict on one proposed fix (lever moved by `pct` %) from logged data alone.

    verified        - the log estimate is clearly non-zero on the helpful side and
                      consistent with the twin (difference within z combined standard
                      errors; pass `twin_se` from twin_effect_se); prints the cut the logs predict.
    logs disagree   - the log estimate is clearly different from the twin's effect.
    logs cannot tell - too few logged moves, fix far outside logged moves, or the log
                      estimate is too noisy. Comes with a sized switchback experiment.
    """
    x = df[lever]
    sd = float(x.std())
    steps = find_steps(x, min_jump_sd * sd, window)
    ev = event_differences(df, lever, kpi, covariates, steps, window, settle)
    est = log_effect(ev, covariates) if len(ev) else {"effect": np.nan, "se": np.inf, "n_events": 0}
    twin_eff = twin.total_effect(scm, lever, kpi)
    delta = twin.to_model_delta(lever, pct, units)
    logged_max = float(ev["d_lever"].abs().max()) if len(ev) else 0.0
    k = df[kpi].to_numpy()
    p0 = float(fm.prob(k).mean())

    def cut(effect):
        return float((p0 - fm.prob(k + effect * delta).mean()) / p0) if p0 > 0 else 0.0

    reasons = []
    if est["n_events"] < min_events:
        reasons.append(f"only {est['n_events']} logged moves of this lever (need {min_events})")
    if abs(delta) > 2.0 * logged_max:
        reasons.append("the fix is more than twice the largest move ever logged")
    lo, hi = est["effect"] - z * est["se"], est["effect"] + z * est["se"]
    helpful = np.sign(-delta) == np.sign(twin_eff)  # the fix moves the KPI down
    if not reasons and not (lo > 0 or hi < 0):
        reasons.append("the log estimate cannot be told apart from no effect")
    out = {"lever": lever, "pct": pct, "n_events": est["n_events"], "log_effect": est["effect"],
           "log_se": est["se"], "log_interval": (float(lo), float(hi)), "twin_effect": twin_eff,
           "largest_logged_move": logged_max, "fix_move": abs(delta),
           "twin_cut": cut(twin_eff), "log_cut": cut(est["effect"]) if np.isfinite(est["effect"]) else None,
           "log_cut_interval": ((cut(lo), cut(hi)) if np.isfinite(est["se"]) else None),
           "events": ev}
    if reasons:
        des = experiment.design(scm, df[kpi], kpi, lever, units)
        out.update(verdict="logs cannot tell", reasons=reasons, experiment=des["chosen"])
    elif abs(est["effect"] - twin_eff) <= z * np.hypot(est["se"], twin_se) and helpful:
        out.update(verdict="verified", reasons=[])
    else:
        out.update(verdict="logs disagree", reasons=[
            f"logs say {est['effect']:+.2f} per unit (95% {lo:+.2f} to {hi:+.2f}), the twin says {twin_eff:+.2f}"])
    return out


def sentence(r: dict, units: dict) -> str:
    v = r["lever"].replace("_", " ")
    if r["verdict"] == "verified":
        a, b = r["log_cut_interval"]
        lo, hi = sorted((a, b))
        return (f"Verified on logged data: {r['n_events']} past moves of {v} show the same effect as the twin. "
                f"The logs alone predict a {100 * r['log_cut']:.0f}% cut ({100 * lo:.0f}–{100 * hi:.0f}%), "
                f"the twin {100 * r['twin_cut']:.0f}%.")
    if r["verdict"] == "logs disagree":
        return f"Logs disagree with the twin about {v}: {r['reasons'][0]}. Check before acting."
    s = f"Logs cannot tell for {v}: " + "; ".join(r["reasons"]) + "."
    e = r.get("experiment")
    if e:
        s += (f" Run a switchback test instead: {v} {e['pct']:+.0f}% on/off for {int(e['steps']):,} steps "
              f"({int(e['cycles'])} cycles).")
    return s
