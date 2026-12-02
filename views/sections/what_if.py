"""What-if simulator: move setpoints, see the twin's predicted failure risk, check it."""
import pandas as pd
import plotly.express as px
import streamlit as st

from causaltwin import simulator, twin
from causaltwin.viz import NEG_COLOR, POS_COLOR
from ctui import components as C
from ctui import data as D

df, truth, disc, dyn, recj = D.load()
KPI, UNITS = truth["kpi"], truth["units"]
CANDIDATES = D.candidates()
R = D.regime()
scm, fm, seg = D.fitted_twin(R)

C.page_header("Decide", "What-if simulator",
              "Move a setpoint and the fitted causal twin predicts the new failure risk. Then check the "
              "prediction against the simulated plant with the same random noise.",
              badges=[(D.REGIME_SHORT[R], "accent")])

C.section("Setpoint changes", "Relative to the nominal value. The decoy is included on purpose: watch it "
          "do nothing.")
with st.container(border=True):
    cols = st.columns(len(CANDIDATES))
    shifts_pct = {}
    for c, v in zip(cols, CANDIDATES):
        u = UNITS[v]
        lab = f"{D.pretty(v)} (%)" + (" · decoy" if v == truth["decoy"] else "")
        shifts_pct[v] = c.slider(lab, -30.0, 30.0, -10.0 if v == "load" else 0.0, 0.5,
                                 help=f"Nominal {u['nominal']:g} {u['unit']}", key=f"wi_{v}")
shifts = {v: twin.to_model_delta(v, p, UNITS) for v, p in shifts_pct.items() if p != 0}
r = twin.what_if(scm, fm, seg[KPI], KPI, shifts)

C.section("Predicted effect")
m1, m2, m3 = st.columns(3)
m1.metric("Failure probability now", f"{100 * r['p_fail_before']:.1f}%", border=True)
m2.metric("After change", f"{100 * r['p_fail_after']:.1f}%",
          delta=f"{-100 * r['rel_reduction']:+.0f}% relative" if shifts else None,
          delta_color="inverse", border=True)
k = UNITS[KPI]
m3.metric(f"{D.pretty(KPI)} shift", f"{r['kpi_shift'] * k['scale']:+.2f} {k['unit']}", border=True)

contrib = pd.DataFrame([{"setpoint": D.pretty(v),
                         "effect on failure risk (pts)": 100 * twin.what_if(
                             scm, fm, seg[KPI], KPI, {v: d})["abs_reduction"] * -1}
                        for v, d in shifts.items()])
if contrib.empty:
    C.empty("All setpoints are at nominal. Move a slider above to see its effect on failure risk.")
else:
    bar = px.bar(contrib, y="setpoint", x="effect on failure risk (pts)", orientation="h",
                 title="Change in failure probability from each setpoint (percentage points)")
    bar.update_traces(marker_color=[NEG_COLOR if x > 0 else POS_COLOR
                                    for x in contrib["effect on failure risk (pts)"]],
                      hovertemplate="%{y}: %{x:+.2f} pts<extra></extra>")
    bar.update_layout(bargap=0.55 if len(contrib) > 1 else 0.7, yaxis_title=None)
    C.chart(bar, height=150 + 50 * len(contrib))

C.section("Verify on the plant", "Apply the same change to the simulated machine and compare.")
if st.button("Check this prediction in the simulator", disabled=not shifts, type="primary",
             icon=":material/play_arrow:"):
    reg = truth["regimes"][R]
    with st.spinner("Running the simulator with the intervention applied…"):
        sim = simulator.simulate(simulator.SimConfig(), shift=shifts)
    w = slice(reg["t_start"] + 50, reg["t_end"])
    p0, p1 = df["fail_prob"].iloc[w].mean(), sim["fail_prob"].iloc[w].mean()
    st.success(f"Simulator, same random noise, intervention applied: failure probability "
               f"{100 * p0:.1f}% → {100 * p1:.1f}% ({100 * (p0 - p1) / p0:+.0f}% relative). "
               f"The twin predicted {100 * r['rel_reduction']:+.0f}%.", icon=":material/check_circle:")
st.caption("The twin is a linear structural causal model fitted on the discovered graph. "
           "A setpoint change shifts the setpoint's level and keeps its normal fluctuation.")
