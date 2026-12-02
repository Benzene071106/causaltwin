"""Plotly figures for the app. Colour-blind-aware palette tuned for the dark UI."""
from __future__ import annotations

import plotly.graph_objects as go

POS_COLOR = "#60A5FA"   # blue: increases
NEG_COLOR = "#FB923C"   # orange: decreases
MUTED = "#64748B"
KPI_COLOR = "#F472B6"
ROLE_COLOR = {"actionable": "#34D399", "decoy": "#FBBF24", "confounder": "#A78BFA",
              "kpi": KPI_COLOR, "state": "#94A3B8", "distractor": "#475569"}
NODE_EDGE = "#0B0F19"
LABEL_COLOR = "#E5E7EB"
LABEL_BG = "rgba(11,15,25,0.82)"

LAYOUT = {
    "ambient_temp": (0.0, 2.2), "load": (0.0, 1.0), "coolant_flow": (0.0, 0.0),
    "spindle_speed": (0.0, -1.0), "motor_temp": (1.2, 0.8), "vibration": (2.2, -0.4),
    "fan_current": (2.2, 2.2), "lube_pressure": (1.2, -1.9), "bearing_stress": (3.3, 0.6),
}


def role_of(v: str, truth: dict) -> str:
    if v == truth["kpi"]:
        return "kpi"
    if v in truth["actionable"]:
        return "actionable"
    if v == truth["decoy"]:
        return "decoy"
    if v == truth["confounder"]:
        return "confounder"
    if v == truth.get("distractor"):
        return "distractor"
    return "state"


def graph_figure(edges: list[dict], truth: dict, title: str = "", height: int = 460,
                 highlight: set | None = None) -> go.Figure:
    """edges: dicts with source, target, lag, and 'weight' (signed) + optional 'confidence'."""
    fig = go.Figure()
    highlight = highlight or set()
    for e in edges:
        if e["source"] == e["target"]:
            continue
        x0, y0 = LAYOUT[e["source"]]
        x1, y1 = LAYOUT[e["target"]]
        w = e.get("weight", 0.0)
        conf = e.get("confidence", 1.0)
        color = POS_COLOR if w >= 0 else NEG_COLOR
        is_hl = (e["source"], e["target"]) in highlight
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.1, standoff=22, startstandoff=18,
            arrowwidth=(1.2 + 2.3 * conf) * (1.8 if is_hl else 1.0),
            arrowcolor=color, opacity=0.35 + 0.65 * conf)
    xs = [LAYOUT[v][0] for v in truth["variables"]]
    ys = [LAYOUT[v][1] for v in truth["variables"]]
    cols = [ROLE_COLOR[role_of(v, truth)] for v in truth["variables"]]
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(size=30, color=cols, line=dict(width=3, color=NODE_EDGE)),
        hovertext=[f"{v} ({role_of(v, truth)})" for v in truth["variables"]],
        hoverinfo="text", showlegend=False))
    for v, x, y in zip(truth["variables"], xs, ys):
        fig.add_annotation(x=x, y=y + 0.32, text=v.replace("_", " "), showarrow=False,
                           font=dict(size=12, color=LABEL_COLOR), bgcolor=LABEL_BG)
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(visible=False, range=[-0.6, 3.9]),
                      yaxis=dict(visible=False, range=[-2.4, 2.8]),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    return fig
