"""Presentation-side views of the twin's own outputs, for the redesigned charts.

Nothing here adds a model or a number of its own: every value is the fitted twin
(twin.what_if / total_effect / causal_paths), the discovered graph in results/, or the
recorded sensor data, arranged for a chart. Cached per regime.
"""
from __future__ import annotations

import numpy as np
import streamlit as st

from causaltwin import twin
from causaltwin.viz import LAYOUT, role_of
from ctui import data as D
from ctui import theme

ROLE_LABEL = {"actionable": "control lever", "decoy": "sensor", "confounder": "environment",
              "kpi": "KPI · stress index", "state": "sensor", "distractor": "sensor"}


def physical(v: str, x):
    u = D.load()[1]["units"][v]
    return u["nominal"] + u["scale"] * np.asarray(x, dtype=float)


def _stable_edges(regime_idx: int):
    disc = D.load()[2]
    return [e for e in disc["regimes"][regime_idx]["bootstrap_confidence"]
            if e["confidence"] >= 0.9 and not e["self_lag"]]


@st.cache_data
def graph_payload(regime_idx: int, window: int = 160):
    """Nodes and edges for ctui/graph.html: the bootstrap-stable discovered graph, each sensor's
    recent values (physical units) and the failure model as the final node."""
    df, truth, *_ = D.load()
    scm, fm, seg = D.fitted_twin(regime_idx)
    V, KPI = truth["variables"], truth["kpi"]
    stable = _stable_edges(regime_idx)
    linked = {e["source"] for e in stable} | {e["target"] for e in stable} | {KPI}
    # column = longest path from a source node in the discovered graph
    depth = {v: 0 for v in V}
    for _ in range(len(V)):
        for e in stable:
            depth[e["target"]] = max(depth[e["target"]], depth[e["source"]] + 1)
    depth[KPI] = max(depth.values())
    for v in V:  # sensors with no trusted link sit in the second column, visibly unconnected
        if v not in linked:
            depth[v] = max(1, depth[KPI] - 1)
    tail = seg.iloc[-window:]
    nodes = []
    for v in V:
        role = role_of(v, truth)
        vals = physical(v, tail[v].to_numpy())
        step = max(1, len(vals) // 48)
        n = {"id": v, "label": D.pretty(v), "role": role, "role_label": ROLE_LABEL[role],
             "value": float(vals[-20:].mean()), "unit": truth["units"][v]["unit"].replace("degC", "°C"),
             "spark": [round(float(x), 4) for x in vals[::step]], "col": depth[v], "row": -LAYOUT[v][1]}
        if v not in linked:
            n["note"] = "No trusted causal link to or from this sensor in the discovered graph."
        if v == truth["decoy"]:
            n.update(tag="symptom", tagBg=theme.rgba(theme.WARN, 0.16), tagFg=theme.WARN,
                     note="Moves with failures (both follow the shop-floor heat) but has no causal path to "
                          "the failure in the discovered graph.")
        nodes.append(n)
    p = D.baseline_risk(regime_idx)
    fp = tail["fail_prob"].to_numpy() if "fail_prob" in tail else None
    nodes.append({"id": "__failure__", "label": "Failure", "role": "failure", "role_label": "outcome · risk per step",
                  "value": f"{100 * p:.1f}%", "unit": "avg risk", "col": depth[KPI] + 1, "row": 0,
                  "spark": [round(float(x), 4) for x in fp[::max(1, len(fp) // 48)]] if fp is not None else [],
                  "note": "Average failure probability over this period, from the twin's logistic failure "
                          "model on the stress index."})
    edges = [{"source": e["source"], "target": e["target"], "lag": e["lag"],
              "weight": round(scm.coefs.get((e["source"], e["target"], e["lag"]), 0.0), 4),
              "confidence": e["confidence"]} for e in stable]
    edges.append({"source": KPI, "target": "__failure__", "lag": None, "weight": 1.0, "kind": "outcome"})
    return nodes, edges


@st.cache_data
def dose_response(regime_idx: int, step: float = 2.5, max_pct: float = 30.0):
    """Predicted failure risk if only one lever changes, from -max_pct to +max_pct (twin.what_if)."""
    truth = D.load()[1]
    scm, fm, seg = D.fitted_twin(regime_idx)
    KPI, U = truth["kpi"], truth["units"]
    grid = np.round(np.arange(-max_pct, max_pct + 1e-9, step), 2)
    out = {}
    for v in D.candidates():
        out[v] = [100 * twin.what_if(scm, fm, seg[KPI], KPI, {v: twin.to_model_delta(v, float(p), U)})
                  ["p_fail_after"] if p != 0 else 100 * D.baseline_risk(regime_idx) for p in grid]
    return grid.tolist(), out


@st.cache_data
def cause_vs_symptom(regime_idx: int):
    """For every sensor: how strongly it moves with failures (correlation, what a predictive model
    sees) against what shifting it would do to the risk (the twin's do-effect for a +1 SD shift)."""
    truth = D.load()[1]
    scm, fm, seg = D.fitted_twin(regime_idx)
    KPI = truth["kpi"]
    rows = []
    for v in truth["variables"]:
        if v == KPI:
            continue
        sd = float(seg[v].std())
        corr = float(np.corrcoef(seg[v], seg["failure"])[0, 1])
        wi = twin.what_if(scm, fm, seg[KPI], KPI, {v: sd})
        rows.append({"var": v, "role": role_of(v, truth), "corr": corr,
                     "effect_pts": -100 * wi["abs_reduction"],
                     "paths": len(twin.causal_paths(scm, v, KPI)),
                     "actionable": v in truth["actionable"]})
    return rows


@st.cache_data
def ranked_paths(regime_idx: int):
    """Every causal path from a lever or the environment to the KPI, strongest first."""
    truth = D.load()[1]
    scm, _, _ = D.fitted_twin(regime_idx)
    out = []
    for v in truth["variables"]:
        if v == truth["kpi"]:
            continue
        for p in twin.causal_paths(scm, v, truth["kpi"]):
            if p["nodes"][0] == v and len(p["nodes"]) > 1 and v in truth["exogenous"]:
                out.append({"source": v, "nodes": p["nodes"], "effect": p["effect"]})
    return sorted(out, key=lambda r: -abs(r["effect"]))


def plant_view(regime_idx: int, pos: int, show_fix: bool) -> dict:
    """Everything the plant schematic needs at row `pos` of the period, from the twin and the data:
    recorded state, the twin's risk, which sensors have a causal path to the failure, and (optionally)
    the same step replayed with the recommended 50% fix applied for the 60 steps before it."""
    from ctui import plant as P
    truth = D.load()[1]
    scm, fm, seg = D.fitted_twin(regime_idx)
    V, KPI, U = truth["variables"], truth["kpi"], truth["units"]
    state = P.state_at(seg, U, V, pos)
    risk = float(fm.prob(np.array([seg[KPI].iloc[pos]]))[0])
    on_path = {v for v in V if v == KPI or twin.causal_paths(scm, v, KPI)}
    out = {"state": state, "risk": risk, "on_path": on_path, "roles": {v: role_of(v, truth) for v in V},
           "failed": bool(seg["failure"].iloc[pos] == 1), "fix": None}
    if show_fix:
        best = next((r for r in D.cached_fix(regime_idx, 50) if r["fix"]), None)
        if best:
            rp = D.replay(regime_idx)
            delta = twin.to_model_delta(best["variable"], best["fix"]["pct"], U)
            t0 = max(rp.L, pos - 60)
            X = rp.run(t0, pos, shift={best["variable"]: delta})
            fstate = P.state_at(seg, U, V, pos, X=X[:, [rp.idx[v] for v in V]])
            paths = twin.causal_paths(scm, best["variable"], KPI)
            out["fix"] = {"variable": best["variable"], "pct": best["fix"]["pct"], "state": fstate,
                          "risk": float(fm.prob(np.array([X[pos, rp.idx[KPI]]]))[0]),
                          "path": paths[0]["nodes"] if paths else []}
    return out


@st.cache_data
def stale_fix(regime_idx: int) -> dict | None:
    """After the plant change: what the fix planned on the healthy regime would do on today's twin."""
    if regime_idx == 0:
        return None
    truth = D.load()[1]
    old = next((r for r in D.cached_fix(0, 50) if r["fix"]), None)
    if not old:
        return None
    scm, fm, seg = D.fitted_twin(regime_idx)
    now = twin.what_if(scm, fm, seg[truth["kpi"]], truth["kpi"],
                       {old["variable"]: twin.to_model_delta(old["variable"], old["fix"]["pct"], truth["units"])})
    return {"variable": old["variable"], "pct": old["fix"]["pct"], "promised": old["fix"]["rel_reduction"],
            "now": now["rel_reduction"]}


@st.cache_data(show_spinner=False)
def fix_checks(regime_idx: int, target: float = 0.5) -> dict:
    """Two checks on the recommended fix, both from the engine (causaltwin.robust, causaltwin.logcheck):
    the robust fix that still reaches the target on the worst 10% of 100 refitted twins, and what the
    logged data alone say about the recommended fix."""
    from causaltwin import logcheck, robust
    truth, disc = D.load()[1], D.load()[2]
    V, KPI, U, ACT = truth["variables"], truth["kpi"], truth["units"], truth["actionable"]
    scm, fm, seg = D.fitted_twin(regime_idx)
    edges = [(e["source"], e["target"], e["lag"]) for e in disc["regimes"][regime_idx]["bootstrap_confidence"]
             if e["confidence"] >= 0.9]
    df = seg.reset_index(drop=True)
    tw = robust.bootstrap_twins(df[V + ["failure"]], edges, KPI, ACT, B=100)
    rb = next((r for r in robust.robust_fix(tw, ACT, U, target) if r["fix"]), None)
    best = next((r for r in D.cached_fix(regime_idx, int(100 * target)) if r["fix"]), None)
    log = None
    if best:
        v = best["variable"]
        cov = [c for c in truth["exogenous"] if c not in ACT] + [a for a in ACT if a != v]
        r = logcheck.check_fix(df, scm, fm, KPI, v, best["fix"]["pct"], U, cov,
                               twin_se=logcheck.twin_effect_se(df[V], edges, v, KPI))
        log = {"verdict": r["verdict"], "sentence": logcheck.sentence(r, U)}
    return {"robust": ({"variable": rb["variable"], "pct": rb["fix"]["pct"], "cvar10": rb["fix"]["cvar10"],
                        "mean": rb["fix"]["mean"], "n": rb["fix"]["n"]} if rb else None),
            "log": log}


def risk_change_label(p0: float, p1: float) -> str:
    """'+405% risk' / '−50% risk': the relative change in failure risk, signed so up means worse."""
    if p0 <= 0:
        return "no baseline risk"
    return f"{100 * (p1 - p0) / p0:+.0f}% risk"  # ASCII sign: st.metric colours the delta from it


def what_if_verdict(sim_p0: float, sim_p1: float, twin_p0: float, twin_p1: float,
                    flat_pct: float = 2.0) -> tuple[str, str]:
    """Message and tone ('good' | 'bad' | 'flat') for the simulator check of a what-if.
    The tone follows the OUTCOME on the plant: a change that raises the risk is shown as bad,
    whether or not the twin predicted it correctly."""
    rel = 100 * (sim_p1 - sim_p0) / sim_p0 if sim_p0 > 0 else 0.0
    tone = "flat" if abs(rel) < flat_pct else ("bad" if rel > 0 else "good")
    head = {"good": "Risk falls", "bad": "Risk rises: this change makes the machine worse",
            "flat": "No real change in risk"}[tone]
    tw = 100 * (twin_p1 - twin_p0) / twin_p0 if twin_p0 > 0 else 0.0
    msg = (f"**{head}.** Simulator, same random noise, change applied: failure probability "
           f"{100 * sim_p0:.1f}% → {100 * sim_p1:.1f}% ({rel:+.0f}% risk). "
           f"The twin predicted {tw:+.0f}% risk.")
    return msg, tone
