"""One call from a data frame to a causal answer, for data the app has never seen
(an uploaded CSV, the event demo). Same engine as everywhere else: PCMCI discovery,
linear twin, smallest-fix search, plus a correlation baseline for contrast."""
from __future__ import annotations

import pandas as pd

from . import assumptions, twin
from .baselines import lagged_correlation_parents
from .discovery import parents_of, run_pcmci
from .events import physical_units

MIN_FAILURES = 5   # fewer failures cannot pin down P(failure | KPI)
MAX_PCT = 30.0     # largest move of a %-of-level lever


def analyse(frame: pd.DataFrame, kpi: str, levers: list[str], exogenous: list[str] | None = None,
            failure_col: str = "failure", tau_max: int = 3, alpha: float = 0.01,
            fdr: bool = False, target_rel_reduction: float = 0.5, kpi_bad: str = "high") -> dict:
    """Discover causes of `kpi`, compare with correlation, and find the smallest fix among
    `levers`. Without a failure column, failure is defined as the KPI in its worst 10%
    (reported as `failure_derived`): its top 10% when `kpi_bad="high"` (temperature,
    vibration), its bottom 10% when `kpi_bad="low"` (yield, oil pressure, efficiency)."""
    if kpi_bad not in ("high", "low"):
        raise ValueError("kpi_bad must be 'high' or 'low'.")
    cols = [c for c in frame.columns if c != failure_col]
    X = frame[cols]
    derived = failure_col not in frame.columns or frame[failure_col].nunique() < 2
    if not derived:
        other = sorted({float(v) for v in frame[failure_col].dropna().unique()} - {0.0, 1.0})
        if other:
            raise ValueError(f"The '{failure_col}' column must hold 0 (no failure) or 1 (failure) per sample; "
                             f"it also has {', '.join(f'{v:g}' for v in other[:3])}.")
    if derived:
        failure = ((frame[kpi] > frame[kpi].quantile(0.9)) if kpi_bad == "high"
                   else (frame[kpi] < frame[kpi].quantile(0.1))).astype(int)
    else:
        failure = frame[failure_col].astype(int)
    if int(failure.sum()) < MIN_FAILURES:
        raise ValueError(f"Only {int(failure.sum())} failure(s) in the data. At least {MIN_FAILURES} are needed "
                         "to learn how the KPI drives failure risk.")
    res = run_pcmci(X, tau_max=tau_max, alpha=alpha, exogenous=exogenous,
                    fdr_method="fdr_bh" if fdr else "none")
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    # Structure checks (assumptions.py): feedback, curvature, same-step, hidden-cause robustness.
    checks = assumptions.check_all(X, edges, kpi, levers, exogenous, tau_max)
    edges_twin = edges + [link for link in checks["feedback_links"] if link not in edges]
    scm = twin.fit_scm(X, edges_twin)
    fm = twin.fit_failure(frame[kpi], failure)
    units = physical_units(X)
    # Closed loop: a lever that follows the plant is moved by shifting its target, and the
    # loop keeps acting, so use the closed-loop effect instead of the open-loop one.
    fb = [v for v in levers if checks["levers"][v]["feedback"]["feedback"]]
    effects = {v: assumptions.closed_loop_effect(scm, v, kpi) for v in fb} or None
    # Never recommend a level the data never showed, nor past a detected turning point.
    caps = {v: assumptions.observed_range_cap(
                X[v], units[v]["nominal"], units[v]["scale"],
                vertex=checks["levers"][v]["curvature"]["vertex"] if checks["levers"][v]["curvature"]["curved"] else None)
            for v in levers}
    # A %-of-level lever also keeps the +-30% limit; an SD-basis lever (a column that crosses
    # zero) is limited by the observed range alone.
    caps = {v: ((min(d, MAX_PCT), min(u, MAX_PCT)) if units[v]["basis"] == "pct" else (d, u))
            for v, (d, u) in caps.items()}
    search = max([MAX_PCT] + [max(c) for c in caps.values()])
    rec = twin.smallest_fix(scm, fm, frame[kpi], kpi, levers, units, max_pct=search,
                            target_rel_reduction=target_rel_reduction, effects=effects, caps=caps)
    combos = twin.combined_fix(scm, fm, frame[kpi], kpi, levers, units, max_pct=search,
                               target_rel_reduction=target_rel_reduction, max_size=min(3, len(levers)),
                               effects=effects, caps=caps)
    # Curved effect: re-size the fix of each flagged lever with the quadratic model, so the
    # predicted cut follows the bend instead of a straight line.
    for x in rec:
        v = x["variable"]
        if not checks["levers"][v]["curvature"]["curved"]:
            continue
        cm = assumptions.curved_model(X, v, kpi, tau_max)
        k = twin.sd_per_pct(v, units)
        lin = (effects or {}).get(v, twin.total_effect(scm, v, kpi)) * twin.to_model_delta(v, 1.0, units)
        cf = assumptions.curved_fix(cm, fm, frame[kpi], twin.to_model_delta(v, 1.0, units),
                                    target_rel_reduction, *caps[v], step=(0.01 / k if k else 0.5),
                                    linear_shift_per_pct=lin)
        x.update(fix=cf["fix"], rel_reduction_at_max_change=cf["best_rel_reduction"], model="curved",
                 curved_best_pct=cf["best_pct"])
    rec.sort(key=lambda r: (twin.move_size(r["variable"], r["fix"]["pct"], units)
                            if any(units[v]["basis"] == "sd" for v in levers) else abs(r["fix"]["pct"]))
             if r["fix"] else float("inf"))
    same_step = [v for v in levers if checks["levers"][v]["same_step"]["same_step"]]
    plan = twin.fix_plan(rec, combos, scm, kpi, [c for c in cols if c not in levers], same_step=same_step,
                         units=units)
    # "Smallest %" depends on where each unit puts its zero (degC vs K): if the lever that
    # needs the smallest move relative to its normal variation (SDs, unit-free) differs from
    # the smallest-% lever, report both so the choice is made on cost, not on units.
    fixed = [x for x in rec if x["fix"]]
    unit_sensitive = None
    if fixed:
        by_sd = min(fixed, key=lambda x: twin.move_size(x["variable"], x["fix"]["pct"], units))
        if by_sd["variable"] != fixed[0]["variable"]:
            unit_sensitive = {"smallest_pct": fixed[0], "smallest_sd": by_sd}
    # Failure is modelled only through the KPI: check that the KPI is what failures follow.
    driver = None if derived else assumptions.failure_driver_check(X, kpi, failure)
    corr = lagged_correlation_parents(X, kpi, max_lag=tau_max)
    causes = parents_of(res["edges"], kpi)
    corr_flag = corr.loc[corr.flagged, "source"].tolist()
    # a look-alike moves with the KPI but has no causal path to it in the discovered graph
    # (indirect causes such as a setpoint acting through motor temperature are not look-alikes)
    reach = {c: twin.total_effect(scm, c, kpi) for c in corr_flag}
    return {"kpi": kpi, "edges": res["edges"], "kpi_causes": causes,
            "correlation_flags": corr_flag,
            "look_alikes": [c for c in corr_flag if abs(reach[c]) < 1e-6],
            "correlation_table": corr, "recommendation": rec,
            "sentence": twin.sentence(rec, units), "units": units, "combos": combos, "plan": plan,
            "plan_sentence": twin.plan_sentence(plan, units, target_rel_reduction), "scm": scm, "fm": fm,
            "failure_derived": bool(derived), "kpi_bad": kpi_bad if derived else ("high" if fm.b1 >= 0 else "low"), "failure_rate": float(failure.mean()),
            "total_effects": {v: (effects or {}).get(v, twin.total_effect(scm, v, kpi)) for v in levers},
            "open_loop_effects": {v: twin.total_effect(scm, v, kpi) for v in fb},
            "checks": checks, "structure_ok": checks["structure_ok"],
            "check_messages": assumptions.messages(
                checks, kpi, {v: (twin.total_effect(scm, v, kpi), effects[v]) for v in fb}), "caps": caps, "unit_sensitive": unit_sensitive,
            "failure_driver": driver}
