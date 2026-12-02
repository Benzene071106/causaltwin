"""Action plan (operator view): what to change, what not to touch, and whether it pays."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin import twin
from ctui import components as C
from ctui import data as D
from ctui import theme

df, truth, disc, dyn, recj = D.load()
KPI, UNITS = truth["kpi"], truth["units"]
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
rreg = recj["regimes"][R]

C.page_header("Overview", "Action plan",
              "One answer for the operator: the smallest setpoint change that halves the failure risk, "
              "why it works, what not to touch, and whether it is worth it at your own costs.",
              badges=[(D.REGIME_SHORT[R], "accent")])

rec0 = D.cached_fix(R, 50)
best0 = next((r for r in rec0 if r["fix"]), None)
p_base = D.baseline_risk(R)

o1, o2 = st.columns([1, 2], gap="large")
with o1:
    C.section("Machine status")
    st.metric("Failure risk per step, this regime", f"{100 * p_base:.0f}%", border=True,
              help="Average P(failure) from the twin's failure model over the regime.")
    st.caption("A failure here is a bearing-stress event the twin is trained to predict. "
               "Target: cut the risk in half with the smallest change.")
    if R == 1:
        st.warning("**Behaviour changed at t ≈ 2000.** The coolant lost half its effect and "
                   "spindle speed started heating the motor. The best lever switched from "
                   "load to spindle speed.", icon=":material/published_with_changes:")
with o2:
    C.section("Do this")
    if best0:
        f0 = best0["fix"]
        with st.spinner("Computing the 90% range from 100 refits…"):
            iv0 = D.cached_interval(R, best0["variable"], f0["pct"])
        verb0 = "Reduce" if f0["pct"] < 0 else "Increase"
        C.callout("Recommended change", f"{verb0} {D.pretty(best0['variable'])} by {abs(f0['pct']):.1f}%",
                  f"{D.pct_label(best0['variable'], f0['pct'])}. Expected: failure risk "
                  f"**{100 * f0['p_fail_before']:.1f}% → {100 * f0['p_fail_after']:.1f}%** "
                  f"(a {100 * f0['rel_reduction']:.0f}% cut; 90% range "
                  f"{100 * iv0['low']:.0f}–{100 * iv0['high']:.0f}%).", tone="good")
        st.markdown("**Why:** " + twin.explain(scm, best0["variable"], KPI))
        chk0 = next((c for c in rreg["simulator_check"] if c["variable"] == best0["variable"]), None)
        if chk0:
            st.caption(f":material/verified: Checked on the simulated plant: a "
                       f"{100 * chk0['simulated_rel_reduction']:.0f}% cut.")
    else:
        C.empty("No single setpoint reaches a 50% cut within ±30% in this regime.")
    C.section("Don't do this")
    C.callout("Correlation trap", f"Don't touch {D.pretty(truth['decoy'])}",
              f"It rises with failures, so correlation and Granger tools flag it, but it has no causal "
              f"path to {D.pretty(KPI)}. Changing it by 30% changes failure risk by 0%.", tone="bad")

st.divider()
C.section("Is it worth it? Your numbers",
          "Enter your own costs. The defaults are placeholders to show the calculation, not real figures.")
with st.container(border=True):
    q1, q2, q3 = st.columns(3)
    cost_fail = q1.number_input("Cost of one failure event", min_value=0.0, value=5_000.0, step=1_000.0,
                                help="Repair, scrap and downtime, in your currency")
    cost_pct = q2.number_input("Cost of a 1% setpoint change, per 1,000 steps", min_value=0.0,
                               value=20_000.0, step=1_000.0, help="For example lost throughput")
    horizon = q3.number_input("Planning horizon (steps)", min_value=100, value=1_000, step=100)

rows_c = []
for r in rec0:
    f = r["fix"]
    pct = f["pct"] if f else (-1 if r["total_effect_on_kpi"] > 0 else 1) * r["max_pct"]
    wi = twin.what_if(scm, fm, seg[KPI], KPI, {r["variable"]: twin.to_model_delta(r["variable"], pct, UNITS)})
    avoided = horizon * wi["abs_reduction"]
    cost = abs(pct) * cost_pct * horizon / 1000
    rows_c.append({"action": f"{D.pretty(r['variable'])} {pct:+.1f}%",
                   "failures avoided": round(avoided, 1),
                   "value of avoided failures": round(avoided * cost_fail),
                   "cost of the change": round(cost),
                   "net": round(avoided * cost_fail - cost)})
cdf = pd.DataFrame(rows_c).sort_values("net", ascending=False)

c_tab, c_fig = st.container(), st.container()
with c_tab:
    st.dataframe(cdf, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%,d") for c in
                                ["value of avoided failures", "cost of the change", "net"]})
    st.caption("Failures avoided = horizon × (risk before − risk after), from the twin. The decoy "
               "row shows what acting on correlation costs: you pay for the change and avoid nothing.")
with c_fig:
    srt = cdf.sort_values("net")
    fig = go.Figure(go.Bar(x=srt["net"], y=srt["action"], orientation="h",
                           marker_color=[theme.GOOD if v > 0 else theme.BAD for v in srt["net"]],
                           hovertemplate="%{y}<br>net %{x:,.0f}<extra></extra>"))
    fig.add_vline(x=0, line_color=theme.BORDER)
    fig.update_layout(title="Net value per action", xaxis_title="net value", bargap=0.4)
    C.chart(fig, height=90 + 46 * len(srt))
