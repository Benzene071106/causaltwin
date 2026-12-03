"""Simulated machine: the dataset with a known causal graph."""
import pandas as pd
import plotly.express as px
import streamlit as st

from ctui import components as C
from ctui import data as D

df, truth, disc, dyn, recj = D.load()
V, KPI = truth["variables"], truth["kpi"]
R = D.regime()

C.page_header("Data", "Simulated machine",
              "Simulated from a known linear lagged causal model, so every claim can be checked against "
              "the truth. Traps are built in on purpose. A 'failure' is an overload event drawn "
              "independently at each step with a probability set by bearing stress; the machine keeps running.",
              badges=[("Simulated · ground truth known", "accent"), (D.REGIME_SHORT[R], "")])

s1, s2, s3, s4 = st.columns(4)
with s1:
    C.stat("Time steps", f"{len(df):,}")
with s2:
    C.stat("Sensors", f"{len(V)}")
with s3:
    C.stat("Failure rate", f"{100 * df['failure'].mean():.1f}%")
with s4:
    C.stat("Regime change", f"t = {truth['regime_change_t']}")
st.markdown("")
C.callout("Built-in traps", "Confounder, decoy, distractor, regime change",
          f"Confounder **{D.pretty(truth['confounder'])}**, decoy **{D.pretty(truth['decoy'])}**, unrelated "
          f"**{D.pretty(truth['distractor'])}**, and a regime change at t = {truth['regime_change_t']}.")

C.section("Sensor time series", "Every third sample shown.")
with st.container(border=True):
    show = st.multiselect("Sensors", V, default=[KPI, "motor_temp", truth["decoy"]], format_func=D.pretty)
if show:
    long = df[show].iloc[::3].reset_index().melt("t", var_name="sensor", value_name="value")
    f = px.line(long, x="t", y="value", color="sensor")
    f.update_traces(line_width=1.4)
    f.add_vline(x=truth["regime_change_t"], line_dash="dash", annotation_text="regime change")
    C.chart(f, height=380, legend_bottom=True)
else:
    C.empty("Pick at least one sensor to plot.")

C.section("Ground-truth causal links", "Hidden from the engine; used only for scoring.")
reg = truth["regimes"][R]
st.dataframe(pd.DataFrame([e for e in reg["edges"] if not e["self_lag"]]), hide_index=True, width="stretch")
st.download_button("Download simulated data (CSV)", D.csv_bytes(), "causaltwin_simulated.csv", "text/csv",
                   icon=":material/download:")
