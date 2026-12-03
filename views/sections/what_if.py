"""What-if lab: move setpoints, see the twin's predicted failure risk, watch the change ripple
through the causal graph, and check it on the simulated plant."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from causaltwin import simulator, twin
from ctui import components as C
from ctui import data as D
from ctui import insight as I
from ctui import theme

df, truth, disc, dyn, recj = D.load()
KPI, UNITS = truth["kpi"], truth["units"]
CANDIDATES = D.candidates()
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
DEFAULTS = {v: (-10.0 if v == "load" else 0.0) for v in CANDIDATES}

C.page_header("Decide", "What-if lab",
              "Move a setpoint and the fitted causal twin predicts the new failure risk. Then check the "
              "prediction against the simulated plant with the same random noise.",
              badges=[(D.REGIME_SHORT[R], "accent")])


def _reset(values):
    for v, x in values.items():
        st.session_state[f"wi_{v}"] = x


left, right = st.columns([1, 1.75], gap="medium")
with left:
    with st.container(border=True):
        st.markdown("**Control levers**")
        st.caption("Change relative to nominal. The decoy is included on purpose: watch it do nothing.")
        shifts_pct = {}
        for v in CANDIDATES:
            u = UNITS[v]
            lab = f"{D.pretty(v)} (%)" + (" · decoy" if v == truth["decoy"] else "")
            st.session_state.setdefault(f"wi_{v}", DEFAULTS[v])
            shifts_pct[v] = st.slider(lab, -30.0, 30.0, step=0.5,
                                      help=f"Nominal {u['nominal']:g} {u['unit']}", key=f"wi_{v}")
            phys = u["nominal"] * (1 + shifts_pct[v] / 100)
            st.markdown(f"<div style='margin:-0.7rem 0 0.4rem;font-size:0.74rem;color:{theme.TEXT_FAINT}' "
                        f"class='ct-mono'>{u['nominal']:g} → {phys:.4g} {u['unit']}</div>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        b1.button("Reset to nominal", on_click=_reset, args=({v: 0.0 for v in CANDIDATES},),
                  icon=":material/restart_alt:", width="stretch")
        b2.button("Load −10%", on_click=_reset, args=(DEFAULTS,), icon=":material/bolt:",
                  width="stretch")

shifts = {v: twin.to_model_delta(v, p, UNITS) for v, p in shifts_pct.items() if p != 0}
r = twin.what_if(scm, fm, seg[KPI], KPI, shifts)

with right:
    m1, m2, m3 = st.columns(3)
    m1.metric("Failure risk now", f"{100 * r['p_fail_before']:.1f}%", border=True)
    m2.metric("After change", f"{100 * r['p_fail_after']:.1f}%",
              delta=I.risk_change_label(r["p_fail_before"], r["p_fail_after"]) if shifts else None,
              delta_color="inverse", border=True)
    k = UNITS[KPI]
    m3.metric(f"{D.pretty(KPI)} shift", f"{r['kpi_shift'] * k['scale']:+.2f} {k['unit']}", border=True)

    # ripple: replay the last 300 steps with the same noise, with and without the change
    rp = D.replay(R)
    n = len(seg)
    t0 = max(rp.L, n - 300)
    base = rp.X[t0:n]
    cf = rp.run(t0, n - 1, shift=shifts)[t0:n] if shifts else base
    tt = np.arange(t0, n) + truth["regimes"][R]["t_start"]
    show = [v for v in ["motor_temp", "vibration", KPI, truth["decoy"]] if v in rp.idx]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[D.pretty(v) + (" · decoy" if v == truth["decoy"] else "")
                                                        for v in show],
                        horizontal_spacing=0.09, vertical_spacing=0.2)
    for i, v in enumerate(show):
        rr, cc = i // 2 + 1, i % 2 + 1
        j = rp.idx[v]
        unit = UNITS[v]["unit"].replace("degC", "°C")
        sm = np.ones(9) / 9  # 9-step moving average so the shift is visible through the noise
        yb = np.convolve(I.physical(v, base[:, j]), sm, mode="valid")
        yc = np.convolve(I.physical(v, cf[:, j]), sm, mode="valid")
        tx = tt[len(tt) - len(yb):]
        fig.add_trace(go.Scatter(x=tx, y=yb, mode="lines", line=dict(color=theme.BASELINE, width=1.4),
                                 name="as recorded", legendgroup="b", showlegend=i == 0,
                                 hovertemplate=f"t=%{{x}}<br>recorded %{{y:.2f}} {unit}<extra></extra>"),
                      row=rr, col=cc)
        fig.add_trace(go.Scatter(x=tx, y=yc, mode="lines",
                                 line=dict(color=theme.ACCENT, width=1.8),
                                 name="with your change (same noise)", legendgroup="c", showlegend=i == 0,
                                 hovertemplate=f"t=%{{x}}<br>with change %{{y:.2f}} {unit}<extra></extra>"),
                      row=rr, col=cc)
        d = float(yc[-100:].mean() - yb[-100:].mean())
        fig.layout.annotations[i].text += f"   <span style='color:{theme.TEXT_MUTED}'>{d:+.2f} {unit}</span>"
    fig.update_annotations(font=dict(size=12, color=theme.TEXT), xanchor="left")
    for k_, ann in enumerate(fig.layout.annotations[:len(show)]):
        ann.update(x=fig.layout[f"xaxis{'' if k_ == 0 else k_ + 1}"].domain[0])
    fig.update_layout(hovermode="x unified", margin=dict(t=36))
    C.chart(fig, height=430, legend_bottom=True)
    st.caption("Ripple through the causal graph: the last 300 steps replayed through the twin's equations with "
               "the same noise, with your change applied from the first step shown (counterfactual replay). "
               "Lines are 9-step moving averages; the number next to each title is the average difference over the last 100 steps.")

C.section("Where the change in risk comes from", "Each lever's own contribution, in percentage points of "
          "failure probability.")
contrib = [(D.pretty(v), -100 * twin.what_if(scm, fm, seg[KPI], KPI, {v: d})["abs_reduction"])
           for v, d in shifts.items()]
if not contrib:
    C.empty("All setpoints are at nominal. Move a slider to see its effect on failure risk.")
else:
    contrib.sort(key=lambda x: x[1])
    fig = go.Figure(go.Bar(
        x=[c[1] for c in contrib], y=[c[0] for c in contrib], orientation="h",
        marker_color=[theme.UP if x > 0.05 else (theme.DOWN if x < -0.05 else theme.BASELINE) for _, x in contrib],
        text=[f"{x:+.2f} pts" for _, x in contrib], textposition="outside", cliponaxis=False,
        textfont=dict(family=theme.MONO, size=11, color=theme.TEXT_MUTED),
        hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>"))
    fig.add_vline(x=0, line_color=theme.BORDER)
    lim = max(abs(x) for _, x in contrib) * 1.35 or 1
    fig.update_layout(title="Change in failure probability from each setpoint",
                      xaxis=dict(title="percentage points  ·  orange raises risk, blue lowers it", range=[-lim, lim]),
                      bargap=0.55 if len(contrib) > 1 else 0.7)
    C.chart(fig, height=150 + 50 * len(contrib))

C.section("Verify on the plant", "Apply the same change to the simulated machine and compare.")
if st.button("Check this prediction in the simulator", disabled=not shifts, type="primary",
             icon=":material/play_arrow:"):
    reg = truth["regimes"][R]
    with st.spinner("Running the simulator with the intervention applied…"):
        sim = simulator.simulate(simulator.SimConfig(), shift=shifts)
    w = slice(reg["t_start"] + 50, reg["t_end"])
    p0, p1 = df["fail_prob"].iloc[w].mean(), sim["fail_prob"].iloc[w].mean()
    st.session_state[f"wi_check_{R}"] = (dict(shifts_pct), float(p0), float(p1))
chk = st.session_state.get(f"wi_check_{R}")
if chk and chk[0] == shifts_pct:  # only show a check for the sliders as they are now
    _, p0, p1 = chk
    msg, tone = I.what_if_verdict(p0, p1, r["p_fail_before"], r["p_fail_after"])
    {"good": st.success, "bad": st.error, "flat": st.info}[tone](
        msg, icon={"good": ":material/trending_down:", "bad": ":material/trending_up:",
                   "flat": ":material/trending_flat:"}[tone])
st.caption("The twin is a linear structural causal model fitted on the discovered graph. "
           "A setpoint change shifts the setpoint's level and keeps its normal fluctuation.")
