"""The causal twin: a linear SCM fitted on the DISCOVERED graph, used for
what-if questions and smallest-fix recommendations.

Pipeline
  1. fit_scm         - OLS for each variable on its discovered lagged parents.
  2. fit_failure     - logistic model P(failure | KPI), learned from data.
  3. total_effect    - long-run effect of shifting one variable's level on the KPI,
                       from the fitted lag coefficients (steady state of the VAR).
  4. what_if         - failure probability after shifting one or more setpoints.
  5. smallest_fix    - smallest % change of an actionable setpoint that reaches a
                       target failure probability.
  6. combined_fix    - several setpoints together, smallest largest move.
  7. fix_plan        - one verdict: single change, combined change, or call maintenance.

Interventions are "shift" interventions: a setpoint moves by delta and keeps its
own noise, which is how an operator changes a machine in practice.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.tools.sm_exceptions import PerfectSeparationError


@dataclass
class SCM:
    names: list[str]
    A: np.ndarray          # (N, N) long-run coefficient sum: A[target, source] = sum over lags
    coefs: dict            # (source, target, lag) -> coef
    intercepts: np.ndarray
    means: np.ndarray
    resid_sd: np.ndarray


def fit_scm(df: pd.DataFrame, edges: list[tuple[str, str, int]]) -> SCM:
    names = list(df.columns)
    idx = {v: i for i, v in enumerate(names)}
    n = len(names)
    A = np.zeros((n, n))
    coefs, b0, sd = {}, np.zeros(n), np.zeros(n)
    X = df.to_numpy()
    max_lag = max([lag for _, _, lag in edges], default=1)
    for tgt in names:
        par = [(s, lag) for s, t, lag in edges if t == tgt]
        y = X[max_lag:, idx[tgt]]
        if par:
            Z = np.column_stack([X[max_lag - lag: len(X) - lag, idx[s]] for s, lag in par])
            Z = sm.add_constant(Z)
            fit = sm.OLS(y, Z).fit()
            b0[idx[tgt]] = fit.params[0]
            for (s, lag), c in zip(par, fit.params[1:]):
                coefs[(s, tgt, lag)] = float(c)
                A[idx[tgt], idx[s]] += c
            sd[idx[tgt]] = float(np.std(fit.resid))
        else:
            b0[idx[tgt]] = y.mean()
            sd[idx[tgt]] = float(np.std(y))
    return SCM(names, A, coefs, b0, X.mean(axis=0), sd)


def spectral_radius(scm: SCM) -> float:
    """Largest |eigenvalue| of the long-run coefficient matrix. Close to 1 means a
    variable barely forgets its past, so small fitted links get amplified many times
    in the steady state and what-if answers become fragile."""
    return float(np.max(np.abs(np.linalg.eigvals(scm.A))))


def total_effect(scm: SCM, source: str, target: str) -> float:
    """d E[target] / d (mean level of source), with source's level set externally.

    Free variables F satisfy m_F = A_FF m_F + A_Fs * m_s at steady state, so
    dm_F/dm_s = (I - A_FF)^-1 A_Fs.
    """
    i_s, i_t = scm.names.index(source), scm.names.index(target)
    if i_s == i_t:
        return 1.0
    F = [i for i in range(len(scm.names)) if i != i_s]
    A_FF = scm.A[np.ix_(F, F)]
    A_Fs = scm.A[F, i_s]
    dm = np.linalg.solve(np.eye(len(F)) - A_FF, A_Fs)
    return float(dm[F.index(i_t)])


@dataclass
class FailureModel:
    b0: float
    b1: float

    def prob(self, kpi: np.ndarray) -> np.ndarray:
        return expit(self.b0 + self.b1 * np.asarray(kpi, dtype=float))


def fit_failure(kpi: pd.Series, failure: pd.Series) -> FailureModel:
    """Logistic P(failure | KPI). Falls back to a lightly L2-penalised fit when the
    classes are (almost) perfectly separated, where plain maximum likelihood diverges."""
    y = failure.to_numpy().astype(int)
    if y.min() == y.max():
        raise ValueError("Failure model needs both failures and non-failures in the data.")
    # Fit on the standardised KPI, then convert back. Maximum likelihood gives the same answer
    # either way, but the penalised fallback does not: on a raw KPI far from zero (e.g. a
    # temperature around 50) the penalty flattens the slope to 0 and every what-if answer
    # collapses to "no change helps".
    k = kpi.to_numpy(dtype=float)
    mu, sd = float(k.mean()), float(k.std())
    sd = sd if sd > 1e-12 else 1.0
    X = sm.add_constant((k - mu) / sd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = sm.Logit(y, X).fit(disp=0)
            ok = fit.mle_retvals["converged"] and np.all(np.abs(fit.params) < 50)
        except (np.linalg.LinAlgError, PerfectSeparationError):
            ok = False
        if not ok:
            fit = sm.Logit(y, X).fit_regularized(alpha=1.0, disp=0)
    a, b = float(fit.params[0]), float(fit.params[1])
    return FailureModel(a - b * mu / sd, b / sd)


def what_if(scm: SCM, fm: FailureModel, kpi_series: pd.Series, kpi: str,
            shifts: dict[str, float], effects: dict[str, float] | None = None) -> dict:
    """Failure probability before/after shifting setpoints (model units).

    Linear SCM: a sustained shift moves the whole KPI series by sum(effect * delta)
    while its fluctuations are unchanged, so we re-score the observed KPI series.
    """
    effects = effects or {}  # measured effects (e.g. from an experiment) override the model
    d_kpi = sum(effects.get(v, total_effect(scm, v, kpi)) * d for v, d in shifts.items())
    k = kpi_series.to_numpy()
    p0 = float(fm.prob(k).mean())
    p1 = float(fm.prob(k + d_kpi).mean())
    return {"shifts": shifts, "kpi_shift": d_kpi, "p_fail_before": p0, "p_fail_after": p1,
            "abs_reduction": p0 - p1, "rel_reduction": (p0 - p1) / p0 if p0 else 0.0}


def sd_per_pct(var: str, units: dict) -> float | None:
    """Standard deviations of the lever moved by a 1% change (None when units carry no
    `sd`, as for the simulator's fixed physical units)."""
    u = units[var]
    return u["nominal"] / u["scale"] / 100.0 / u["sd"] if u.get("sd") else None


def move_size(var: str, pct: float, units: dict) -> float:
    """Size of a move used to compare levers: in SDs when known (unit-free), else in %."""
    k = sd_per_pct(var, units)
    return abs(pct) * k if k else abs(pct)


def move_text(var: str, pct: float, units: dict) -> str:
    """'8.0% (0.57 SD)' for a %-basis column, '0.8 (0.57 SD)' for an SD-basis one, '8.0%'
    for the simulator's units. Unsigned; the caller says reduce or increase."""
    u = units[var]
    k = sd_per_pct(var, units)
    if not k:
        return f"{abs(pct):.1f}%"
    if u.get("basis") == "sd":
        return f"{abs(pct) / 100 * u['nominal']:.3g} ({abs(pct) * k:.2f} SD)"
    p = f"{abs(pct):.1f}" if abs(pct) >= 1 else f"{abs(pct):.2g}"
    return f"{p}% ({abs(pct) * k:.2f} SD)"


def to_model_delta(var: str, pct: float, units: dict) -> float:
    """Convert a % change of the physical nominal value into model units."""
    u = units[var]
    return pct / 100.0 * u["nominal"] / u["scale"]


def smallest_fix(scm: SCM, fm: FailureModel, kpi_series: pd.Series, kpi: str,
                 candidates: list[str], units: dict, target_rel_reduction: float = 0.5,
                 max_pct: float = 30.0, step: float = 0.5,
                 effects: dict[str, float] | None = None,
                 caps: dict[str, tuple[float, float]] | None = None) -> list[dict]:
    """For each candidate setpoint, the smallest |% change| that cuts failure
    probability by `target_rel_reduction`, searching both directions.

    `caps` = {var: (max_down_pct, max_up_pct)} limits moves further, e.g. to the range the
    lever covered in the data (assumptions.observed_range_cap); a lever without a cap may
    move up to `max_pct` either way."""
    out = []
    grid = np.arange(step, max_pct + 1e-9, step)
    caps = caps or {}
    for v in candidates:
        eff = (effects or {}).get(v, total_effect(scm, v, kpi))
        down, up = caps.get(v, (max_pct, max_pct))
        k = sd_per_pct(v, units)
        # with SDs known, search in steps of 0.01 SD: a lever whose whole range is a fraction
        # of a % of its level (a temperature logged far from zero) must still be searchable
        vgrid = np.arange(0.01 / k, max_pct + 1e-9, 0.01 / k) if k else grid
        best = None
        for pct in vgrid:
            for sign in (-1, 1):
                if pct > (down if sign < 0 else up) + 1e-9:
                    continue
                r = what_if(scm, fm, kpi_series, kpi, {v: to_model_delta(v, sign * pct, units)},
                            effects)
                if r["rel_reduction"] >= target_rel_reduction:
                    best = {"pct": float(round(sign * pct, 6)), **r}
                    break
            if best:
                break
        # effect of the max allowed change, to show "negligible" variables
        # helpful direction: lower the KPI if failures rise with it, raise it if they fall
        sign = -1 if eff * _kpi_dir(fm) > 0 else 1
        lim = min(max_pct, down if sign < 0 else up)
        at_max = what_if(scm, fm, kpi_series, kpi, {v: to_model_delta(v, sign * lim, units)},
                         effects)
        out.append({"variable": v, "total_effect_on_kpi": eff, "fix": best,
                    "rel_reduction_at_max_change": at_max["rel_reduction"],
                    "max_pct": lim})
    # Smallest move first: in % of level, unless some lever has no meaningful % (a column
    # that crosses zero), in which case every lever is compared in SDs.
    by_sd = any(units[v].get("basis") == "sd" for v in candidates)
    out.sort(key=lambda r: (move_size(r["variable"], r["fix"]["pct"], units) if by_sd
                            else abs(r["fix"]["pct"])) if r["fix"] else np.inf)
    return out


def _kpi_dir(fm: FailureModel) -> int:
    """+1 when failure risk rises with the KPI (high is bad), -1 when it falls (low is bad)."""
    return 1 if fm.b1 >= 0 else -1


def _per_pct_kpi_effect(scm: SCM, kpi: str, v: str, units: dict,
                        effects: dict[str, float] | None) -> float:
    """KPI shift (model units) caused by a +1% change of setpoint v."""
    eff = (effects or {}).get(v, total_effect(scm, v, kpi))
    return eff * to_model_delta(v, 1.0, units)


def combined_fix(scm: SCM, fm: FailureModel, kpi_series: pd.Series, kpi: str,
                 levers: list[str], units: dict, target_rel_reduction: float = 0.5,
                 max_pct: float = 30.0, max_size: int = 2,
                 effects: dict[str, float] | None = None, tol: float = 0.05,
                 caps: dict[str, tuple[float, float]] | None = None) -> list[dict]:
    """Fixes that move SEVERAL setpoints at once, each by the same (smallest) % in
    its helpful direction.

    Why the same %: in a linear twin the cheapest fix in total % moved is always a
    single lever, so a combination only helps when (a) no single setpoint can reach
    the target within +-max_pct, or (b) the plant prefers several small moves to one
    large one. Both are answered by minimising the LARGEST single move, which puts
    every lever in the combination at the same |%|.

    Returns one entry per combination of 2..max_size levers that can move the KPI,
    sorted by the % needed (unreachable ones last). Each reachable entry is
    re-scored with what_if, so the numbers come from the same twin as everything else.
    """
    from itertools import combinations

    # signed so that moving a lever AGAINST per[v] lowers failure risk, whichever way the
    # KPI is bad (failures may rise or fall with it)
    per = {v: _per_pct_kpi_effect(scm, kpi, v, units, effects) * _kpi_dir(fm) for v in levers}
    useful = [v for v in levers if abs(per[v]) > 1e-12]

    # Moves are equal in SIZE: in SDs when the units carry them (uploads: unit-free), else in %.
    g = {v: (1.0 / sd_per_pct(v, units) if sd_per_pct(v, units) else 1.0) for v in levers}  # % per size unit
    in_sd = any(sd_per_pct(v, units) for v in levers)
    tol = 0.005 if in_sd else tol

    def apply(combo, size):
        shifts = {v: to_model_delta(v, -np.sign(per[v]) * size * g[v], units) for v in combo}
        return what_if(scm, fm, kpi_series, kpi, shifts, effects)

    caps = caps or {}

    def limit(combo):  # every lever moves the same size, so the tightest cap binds them all
        return min([max_pct / g[v] for v in combo] +
                   [caps[v][0 if per[v] > 0 else 1] / g[v] for v in combo if v in caps])

    out = []
    for k in range(2, max_size + 1):
        for combo in combinations(useful, k):
            lim = limit(combo)
            at_max = apply(combo, lim)
            entry = {"levers": list(combo), "rel_reduction_at_max_change": at_max["rel_reduction"],
                     "max_pct": lim, "fix": None}
            if at_max["rel_reduction"] >= target_rel_reduction:
                lo, hi = 0.0, lim
                while hi - lo > tol:  # failure risk falls monotonically as every lever moves further
                    mid = (lo + hi) / 2
                    if apply(combo, mid)["rel_reduction"] >= target_rel_reduction:
                        hi = mid
                    else:
                        lo = mid
                pct = float(np.ceil(hi / tol) * tol)
                r = apply(combo, pct)
                entry["fix"] = {"pct_each": pct, "size_unit": "sd" if in_sd else "%",
                                "moves": {v: float(-np.sign(per[v]) * pct * g[v]) for v in combo},
                                **{k2: r[k2] for k2 in ("p_fail_before", "p_fail_after",
                                                        "abs_reduction", "rel_reduction")}}
            out.append(entry)
    out.sort(key=lambda e: e["fix"]["pct_each"] if e["fix"] else np.inf)
    return out  # pct_each is the common move size, in the unit given by fix["size_unit"]


def fix_plan(rec: list[dict], combos: list[dict], scm: SCM, kpi: str,
             not_actionable: list[str], same_step: list[str] | None = None,
             units: dict | None = None) -> dict:
    """One verdict for the operator.

    single      - one setpoint change reaches the target (the usual answer);
                  `gentler` is the best combination, if it needs a smaller largest move.
    combined    - no single setpoint can, but moving several together can.
    cannot_tell - a lever moves with the KPI within one sample (assumptions.same_step_check),
                  and either it is the lever the fix would use or no fix is found. A lagged twin
                  cannot see a same-step effect, nor tell it from a hidden common cause, so
                  neither "change this lever" nor "no lever helps" is founded. `estimate` keeps
                  the twin's lagged-only fix for that lever, shown as unconfirmed.
    maintenance - no allowed setpoint change reaches the target. The remaining risk
                  comes from causes the operator cannot set, so the right action is an
                  inspection or maintenance call, not a setpoint change. `drivers`
                  lists those causes by the size of their effect on the KPI.
    """
    best = next((r for r in rec if r["fix"]), None)
    combo = next((c for c in combos if c["fix"]), None)
    flagged = set(same_step or [])
    if best and best["variable"] in flagged:
        return {"kind": "cannot_tell", "same_step": sorted(flagged), "estimate": best}
    if not best and combo and flagged & set(combo["levers"]):
        return {"kind": "cannot_tell", "same_step": sorted(flagged), "estimate": None}
    if best:
        one = (move_size(best["variable"], best["fix"]["pct"], units) if units
               else abs(best["fix"]["pct"]))
        gentler = combo if combo and combo["fix"]["pct_each"] < one - 1e-9 else None
        return {"kind": "single", "single": best, "gentler": gentler}
    if combo:
        return {"kind": "combined", "combined": combo}
    if flagged:
        return {"kind": "cannot_tell", "same_step": sorted(flagged), "estimate": None}
    drivers = []
    for v in not_actionable:
        if v in scm.names and v != kpi:
            e = total_effect(scm, v, kpi)
            if abs(e) > 0.05:
                drivers.append({"variable": v, "total_effect_on_kpi": e})
    drivers.sort(key=lambda d: -abs(d["total_effect_on_kpi"]))
    best_any = max([r["rel_reduction_at_max_change"] for r in rec] +
                   [c["rel_reduction_at_max_change"] for c in combos], default=0.0)
    return {"kind": "maintenance", "best_reachable": best_any, "drivers": drivers}


def plan_sentence(plan: dict, units: dict, target_rel_reduction: float) -> str:
    """Plain-language verdict that matches fix_plan."""
    def move(v, pct):
        return f"{'reduce' if pct < 0 else 'increase'} {_name(v)} by {move_text(v, pct, units)}"

    def size(x, fix):
        return f"{x:.2f} SD" if fix.get("size_unit") == "sd" else f"{x:.1f}%"

    if plan["kind"] == "single":
        g = plan["gentler"]
        if not g:
            return "One setpoint change is enough; no combination needs a smaller move."
        f = g["fix"]
        moves = " and ".join(move(v, p) for v, p in f["moves"].items())
        one = plan["single"]
        return (f"Gentler alternative: {moves} at the same time. No setpoint moves more than "
                f"{size(f['pct_each'], f)} (instead of {move_text(one['variable'], one['fix']['pct'], units)} on one), "
                f"for a {100 * f['rel_reduction']:.0f}% cut.")
    if plan["kind"] == "combined":
        f = plan["combined"]["fix"]
        moves = " and ".join(move(v, p) for v, p in f["moves"].items())
        return (f"No single setpoint reaches a {100 * target_rel_reduction:.0f}% cut, but together they "
                f"can: {moves}. Failure probability {100 * f['p_fail_before']:.1f}% → "
                f"{100 * f['p_fail_after']:.1f}% ({100 * f['rel_reduction']:.0f}% cut).")
    if plan["kind"] == "cannot_tell":
        names = ", ".join(_name(v) for v in plan["same_step"])
        est = plan.get("estimate")
        head = (f"Cannot tell from this data. The twin's lagged-only estimate is to "
                f"{'reduce' if est['fix']['pct'] < 0 else 'increase'} {_name(est['variable'])} by "
                f"{abs(est['fix']['pct']):.1f}% ({100 * est['fix']['rel_reduction']:.0f}% cut), but it is unconfirmed: "
                if est else
                f"Cannot tell from this data: no lever reaches a {100 * target_rel_reduction:.0f}% cut in the twin, but ")
        return (head + f"{names} moves together with the KPI within a single sample. Either the effect lands "
                "faster than the logging interval (the real effect may be larger, or missed), or a hidden cause "
                "drives both (the real effect may be zero). The twin only sees effects that take at least one "
                "sample. Log faster, or run a short switchback test on the lever, before acting or calling "
                "maintenance.")
    s = (f"Call maintenance: no allowed setpoint change reaches a {100 * target_rel_reduction:.0f}% cut "
         f"(the best any change or combination can do is {100 * plan['best_reachable']:.0f}%).")
    if plan["drivers"]:
        names = ", ".join(_name(d["variable"]) for d in plan["drivers"][:3])
        s += f" The remaining risk is driven by causes the operator cannot set: {names}."
    return s


def _name(v: str) -> str:
    return v.replace("_", " ")


def sentence(rec: list[dict], units: dict, negligible_below: float = 0.02) -> str:
    """The problem statement's output format."""
    best = next((r for r in rec if r["fix"]), None)
    neg = [r for r in rec if r["rel_reduction_at_max_change"] < negligible_below]
    if not best:
        return "No single setpoint change within the allowed range reaches the target."
    f = best["fix"]
    verb = "Reducing" if f["pct"] < 0 else "Increasing"
    s = (f"{verb} {_name(best['variable'])} by {move_text(best['variable'], f['pct'], units)} is predicted to reduce failure "
         f"probability by {100 * f['rel_reduction']:.0f}% "
         f"({100 * f['p_fail_before']:.1f}% → {100 * f['p_fail_after']:.1f}%)")
    if neg:
        z = neg[0]
        at = (f"{z['max_pct']:.0f}% change" if not sd_per_pct(z["variable"], units)
              else f"a {move_text(z['variable'], z['max_pct'], units)} change")
        s += (f", while changing {_name(z['variable'])} produces negligible improvement "
              f"({100 * z['rel_reduction_at_max_change']:.1f}% even at {at})")
    return s + "."


def causal_paths(scm: SCM, source: str, target: str, max_len: int = 5) -> list[dict]:
    """All directed paths source -> target in the fitted graph, with the product of
    long-run coefficients along each path (sums to the total effect for a DAG)."""
    names, A = scm.names, scm.A
    i_s, i_t = names.index(source), names.index(target)
    paths = []

    def dfs(node, path):
        if len(path) > max_len:
            return
        if node == i_t and len(path) > 1:
            paths.append(list(path))
            return
        for nxt in range(len(names)):
            if nxt != node and nxt not in path and abs(A[nxt, node]) > 1e-9:
                dfs(nxt, path + [nxt])

    dfs(i_s, [i_s])
    out = []
    for p in paths:
        steps = [(names[a], names[b], float(A[b, a] / (1 - A[b, b]))) for a, b in zip(p, p[1:])]
        eff = 1.0
        for _, _, c in steps:
            eff *= c
        out.append({"nodes": [names[i] for i in p], "steps": steps, "effect": eff})
    return sorted(out, key=lambda r: -abs(r["effect"]))


def explain(scm: SCM, source: str, target: str) -> str:
    paths = causal_paths(scm, source, target)
    if not paths:
        return (f"**{_name(source)}** has no causal path to {_name(target)} in the discovered "
                f"graph, so changing it cannot move {_name(target)}, however strongly the two "
                f"are correlated.")
    parts = []
    for p in paths:
        chain = " → ".join(_name(n) for n in p["nodes"])
        parts.append(f"{chain} (strength {p['effect']:+.2f})")
    n = len(paths)
    return (f"**{_name(source)}** affects {_name(target)} through {n} causal "
            f"path{'s' if n != 1 else ''}: "
            + "; ".join(parts) + ".")


def effect_interval(df: pd.DataFrame, edges: list[tuple[str, str, int]], kpi: str,
                    shifts: dict[str, float], failure_col: str = "failure", B: int = 200,
                    block: int = 50, q: tuple[float, float] = (0.05, 0.95),
                    seed: int = 0) -> dict:
    """Uncertainty of a what-if prediction: refit the twin (SCM + failure model) on B
    moving-block bootstrap resamples of the data and recompute the relative cut in
    failure probability. Returns the q-quantiles (default: a 90% range)."""
    rng = np.random.default_rng(seed)
    n = len(df)
    nb = int(np.ceil(n / block))
    vals = []
    cols = [c for c in df.columns if c != failure_col]
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, nb)
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        sample = df.iloc[ix].reset_index(drop=True)
        if sample[failure_col].nunique() < 2:
            continue
        scm_b = fit_scm(sample[cols], edges)
        fm_b = fit_failure(sample[kpi], sample[failure_col])
        vals.append(what_if(scm_b, fm_b, sample[kpi], kpi, shifts)["rel_reduction"])
    vals = np.asarray(vals)
    lo, hi = np.quantile(vals, q)
    return {"low": float(lo), "high": float(hi), "median": float(np.median(vals)),
            "level": q[1] - q[0], "B": int(len(vals))}


def total_effect_safe(rec: list[dict], var: str) -> float:
    """Total effect of `var` on the KPI as stored in a smallest_fix result (0 if absent)."""
    return next((r["total_effect_on_kpi"] for r in rec if r["variable"] == var), 0.0)
