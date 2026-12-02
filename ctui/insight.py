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
