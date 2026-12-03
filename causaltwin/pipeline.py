"""One call from a data frame to a causal answer, for data the app has never seen
(an uploaded CSV, the event demo). Same engine as everywhere else: PCMCI discovery,
linear twin, smallest-fix search, plus a correlation baseline for contrast."""
from __future__ import annotations

import pandas as pd

from . import twin
from .baselines import lagged_correlation_parents
from .discovery import parents_of, run_pcmci
from .events import physical_units

MIN_FAILURES = 5   # fewer failures cannot pin down P(failure | KPI)


def analyse(frame: pd.DataFrame, kpi: str, levers: list[str], exogenous: list[str] | None = None,
            failure_col: str = "failure", tau_max: int = 3, alpha: float = 0.01,
            fdr: bool = False, target_rel_reduction: float = 0.5) -> dict:
    """Discover causes of `kpi`, compare with correlation, and find the smallest fix among
    `levers`. Without a failure column, failure is defined as the KPI in its top 10%
    (reported as `failure_derived`)."""
    cols = [c for c in frame.columns if c != failure_col]
    X = frame[cols]
    derived = failure_col not in frame.columns or frame[failure_col].nunique() < 2
    if not derived:
        other = sorted({float(v) for v in frame[failure_col].dropna().unique()} - {0.0, 1.0})
        if other:
            raise ValueError(f"The '{failure_col}' column must hold 0 (no failure) or 1 (failure) per sample; "
                             f"it also has {', '.join(f'{v:g}' for v in other[:3])}.")
    failure = ((frame[kpi] > frame[kpi].quantile(0.9)).astype(int) if derived
               else frame[failure_col].astype(int))
    if int(failure.sum()) < MIN_FAILURES:
        raise ValueError(f"Only {int(failure.sum())} failure(s) in the data. At least {MIN_FAILURES} are needed "
                         "to learn how the KPI drives failure risk.")
    res = run_pcmci(X, tau_max=tau_max, alpha=alpha, exogenous=exogenous,
                    fdr_method="fdr_bh" if fdr else "none")
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(X, edges)
    fm = twin.fit_failure(frame[kpi], failure)
    units = physical_units(X)
    rec = twin.smallest_fix(scm, fm, frame[kpi], kpi, levers, units,
                            target_rel_reduction=target_rel_reduction)
    combos = twin.combined_fix(scm, fm, frame[kpi], kpi, levers, units,
                               target_rel_reduction=target_rel_reduction, max_size=min(3, len(levers)))
    plan = twin.fix_plan(rec, combos, scm, kpi, [c for c in cols if c not in levers])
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
            "failure_derived": bool(derived), "failure_rate": float(failure.mean()),
            "total_effects": {v: twin.total_effect(scm, v, kpi) for v in levers}}
