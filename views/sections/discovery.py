"""Causal discovery: the causal circuit, symptoms vs causes, graph quality and the method table."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ctui import components as C
from ctui import data as D
from ctui import insight as I
from ctui import theme

df, truth, disc, dyn, recj = D.load()
V, KPI = truth["variables"], truth["kpi"]
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
dreg = disc["regimes"][R]

C.page_header("Causal engine", "Causal discovery",
              "Causes, not correlations. The causal engine (PCMCI) learns which sensor drives which, with time lags, and "
              "a 100-run bootstrap keeps only the links that hold up. Scored against the simulator's "
              "known ground truth.",
              badges=[(D.REGIME_SHORT[R], "accent"), (f"α = {disc['alpha']} · max lag {disc['tau_max']}", "")])

# ---------------------------------------------------------------- the causal circuit
C.section("The causal circuit", "Each card is a sensor with its recent readings; each arrow is a link the engine "
          "found in at least 90% of bootstrap runs, labelled with its time lag. Hover a card to trace what "
          "drives it and what it drives; hover an arrow for its strength.")
nodes, edges = I.graph_payload(R)
C.causal_graph(nodes, edges, height=500, key=f"circuit_{R}")

# ---------------------------------------------------------------- quality metrics
s, ss = dreg["pcmci_score"], dreg["stable_graph_score"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Precision", f"{ss['precision']:.2f}", help="Edges found in ≥90% of bootstrap runs", border=True)
m2.metric("Recall", f"{ss['recall']:.2f}", border=True)
m3.metric("SHD", ss["shd_summary"], help="Structural Hamming distance, 0 = identical", border=True)
m4.metric("Cause-search runtime", f"{dreg['runtime_s']['pcmci']} s", border=True,
          help=f"Single PCMCI run (the cause-search method): precision {s['precision']:.2f}, recall {s['recall']:.2f}.")
st.caption(f"Bootstrap-stable graph (≥90% of {disc['bootstrap_samples']} block resamples) vs. all lagged "
           f"links of the ground truth.")

# ---------------------------------------------------------------- symptoms vs causes
C.section("Symptoms vs causes",
          "What a predictive model sees (how strongly a sensor moves with failures) against what the twin says "
          "would happen if you shifted it by one standard deviation. Only the vertical axis tells you what to act on.")
rows = I.cause_vs_symptom(R)


def kind(r):
    if abs(r["effect_pts"]) >= 0.5:
        return "cause"
    return "symptom" if abs(r["corr"]) >= 0.1 else "none"


q1, q2 = st.columns([1.35, 1], gap="medium")
with q1:
    xs = [abs(r["corr"]) for r in rows]
    ys = [abs(r["effect_pts"]) for r in rows]
    xm, ym = max(xs) * 1.25, max(ys) * 1.22
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0.1, x1=xm, y0=0, y1=0.5 + ym * 0.04, fillcolor=theme.rgba(theme.WARN, 0.07),
                  line_width=0, layer="below")
    fig.add_annotation(x=xm, y=ym * 0.06, text="SYMPTOMS · move with failure, no effect", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(family=theme.MONO, size=10, color=theme.WARN))
    fig.add_annotation(x=0.005, y=ym, text="ACTIONABLE CAUSES HIDE HERE · weak correlation, real effect",
                       showarrow=False, xanchor="left", yanchor="top",
                       font=dict(family=theme.MONO, size=10, color=theme.TEXT_FAINT))
    POS = {"load": "middle left", "coolant_flow": "top center", "spindle_speed": "bottom center",
           "lube_pressure": "top right", "fan_current": "top center"}
    style = {"cause": (theme.UP, "circle"), "symptom": (theme.WARN, "diamond"), "none": (theme.BASELINE, "circle-open")}
    for k, label in [("cause", "cause (big marker = lever you can set)"), ("symptom", "symptom: correlated only"),
                     ("none", "no relation")]:
        sel = [r for r in rows if kind(r) == k]
        if not sel:
            continue
        col, sym = style[k]
        fig.add_trace(go.Scatter(
            x=[abs(r["corr"]) for r in sel], y=[abs(r["effect_pts"]) for r in sel], mode="markers+text",
            name=label, text=[D.pretty(r["var"]) for r in sel],
            textposition=[POS.get(r["var"], "top center") for r in sel], textfont=dict(size=11, color=theme.TEXT_MUTED),
            marker=dict(color=col, size=[16 if r["actionable"] else 11 for r in sel], symbol=sym,
                        line=dict(color=theme.CARD, width=2)),
            customdata=[[r["corr"], r["effect_pts"], r["paths"]] for r in sel],
            hovertemplate="<b>%{text}</b><br>correlation with failure %{customdata[0]:+.2f}"
                          "<br>do(+1 SD) → risk %{customdata[1]:+.1f} pts<br>causal paths: %{customdata[2]}"
                          "<extra></extra>"))
    fig.update_layout(title="Correlation vs causal effect",
                      xaxis=dict(title="|correlation with failure|  (what a predictive model sees)", range=[0, xm]),
                      yaxis=dict(title="|change in risk if shifted 1 SD| (pts)", range=[-ym * 0.04, ym * 1.08]))
    C.chart(fig, height=420, legend_bottom=True)
with q2:
    order = sorted(rows, key=lambda r: (-abs(r["effect_pts"]), -abs(r["corr"])))
    chip_rows = []
    for r in order:
        k = kind(r)
        if k == "cause" and r["actionable"]:
            c, tag, why = "lever", "cause · lever", f"You can set it. {r['paths']} causal path(s) to the failure."
        elif k == "cause":
            c, tag, why = "cause", "cause", ("Not a setpoint: act on the levers that drive it."
                                              if r["role"] != "confounder" else "Environment: not controllable.")
        elif k == "symptom":
            c, tag, why = "symptom", "symptom", "Moves with failures, but shifting it changes nothing."
        else:
            c, tag, why = "none", "no effect", "Neither correlated nor causal."
        chip_rows.append((c, tag, D.pretty(r["var"]), why, f"{r['effect_pts']:+.1f} pts"))
    C.card("Every sensor, classified", C.chips(chip_rows), C.badge("risk change per +1 SD"))

# ---------------------------------------------------------------- method table
C.section(f"Direct causes of {D.pretty(KPI)}", "Three methods vs. the ground truth. Shaded cells disagree "
          "with the truth.")
kp = dreg["kpi_parents"]
trows = []
for v in [x for x in V if x != KPI]:
    name = f"{D.pretty(v)} (decoy)" if v == truth["decoy"] else D.pretty(v)
    trows.append({"sensor": name,
                  "truth": "cause" if v in kp["truth"] else "—",
                  "correlation": "cause" if v in kp["lagged_corr"] else "—",
                  "Granger": "cause" if v in kp["granger"] else "—",
                  "CausalTwin": "cause" if v in kp["pcmci"] else "—"})
tdf = pd.DataFrame(trows)


def _mark(col):
    return [("background-color: rgba(242,85,90,0.18); color: #FF9EA1"
             if (val == "cause") != (t == "cause") else "")
            for val, t in zip(col, tdf["truth"])]


t1, t2 = st.columns([1.35, 1], gap="medium")
with t1:
    st.dataframe(tdf.style.apply(_mark, subset=["correlation", "Granger", "CausalTwin"]),
                 hide_index=True, width="stretch")
with t2:
    C.callout("Why it matters", f"{D.pretty(truth['decoy'])} is a decoy",
              f"Correlation and Granger both flag **{D.pretty(truth['decoy'])}**, a fan that only spins up "
              f"when the shop floor is hot. Changing it would do nothing. CausalTwin conditions on "
              f"{D.pretty(truth['confounder'])} and rejects it.", tone="warn")
