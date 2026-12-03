"""AI4I 2020: a synthetic dataset used as a rule twin with a published mechanism."""
import pandas as pd
import streamlit as st

from causaltwin import ai4i as ai4i_mod
from ctui import components as C
from ctui import data as D

res, fixes, raw = D.load_ai4i()
v = res["verification_on_published_rules"]["no_tool_change"]
n = res["naive_correlation_policy"]

C.page_header("Data", "AI4I 2020 · synthetic data",
              "**AI4I 2020 Predictive Maintenance** (UCI Machine Learning Repository, CC BY 4.0), a **synthetic** "
              "dataset of 10,000 rows (one row is a data point, not a separate machine). It has no "
              "time axis, so it is used as a **rule twin**: its documented generator says exactly which "
              "physical thresholds cause each failure mode, so the true mechanism is known. Recovering it shows "
              "the method works on data we did not generate; it is not real plant data.",
              badges=[("Synthetic data", "accent"),
                      ("Counts match published" if res["counts"]["ok"] else "Count mismatch",
                       "good" if res["counts"]["ok"] else "bad")])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Machines", f"{res['counts']['got']['rows']:,}", border=True,
          help=f"{res['counts']['got']['failure']} failures. Integrity check: row and failure-mode counts "
               "match the published dataset.")
m2.metric("At-risk machines that really failed", f"{res['at_risk_actual_failures']} / {res['at_risk_machines']}",
          border=True)
m3.metric("Fixed by CausalTwin's smallest change", f"{v['fixed_under_published_rules']} / {res['at_risk_machines']}",
          help="Checked against the published rules, not the learned ones", border=True)
m4.metric("Fixed by 'reduce torque 10%' (correlation)", f"{n['fixed']} / {n['at_risk']}",
          help="Torque has the highest correlation with failure", border=True)
st.caption(f"Median fix: {res['median_fix_cost_pct']:.0f}% total change. "
           f"{res['fixes_needing_an_increase']} of the fixes need speed or torque to go "
           f"**up**, which a correlation-driven rule would never suggest. "
           f"Low-power machines fixed by the correlation rule: {n['low_power_fixed']} of "
           f"{n['low_power_machines']}.")

C.section("Failure thresholds learned from data vs. the published mechanism")
cmp_df = pd.DataFrame(res["learned_vs_published"])
names = {"hdf_dT": "Heat dissipation: temp. difference (K)",
         "hdf_speed": "Heat dissipation: speed (rpm)", "pwf_low": "Power too low (W)",
         "pwf_high": "Power too high (W)", "osf_L": "Overstrain, type L (min·Nm)",
         "osf_M": "Overstrain, type M (min·Nm)", "osf_H": "Overstrain, type H (min·Nm)",
         "twf_low": "Tool wear (min), random 200–240"}
cmp_df["rule"] = cmp_df["rule"].map(names)
st.dataframe(cmp_df, hide_index=True, width="stretch")
st.caption("Tool-wear failure is random inside 200–240 min in the generator, so no single "
           "threshold exists; the learned 224.5 min falls inside that window. Overstrain for "
           "type H rests on only 2 failures.")

C.section("Smallest fix for one machine", "Pick any at-risk row; the fix is checked on the generator's published rules.")
ok = fixes.dropna(subset=["fix_cost"])
modes = dict(zip(ok["UDI"], ok["modes"]))
with st.container(border=True):
    udi = st.selectbox("Machine (UDI)", ok["UDI"].tolist(), format_func=lambda u: f"{u} · {modes[u]}")
row = ok.set_index("UDI").loc[udi].to_dict() | {"UDI": udi}
C.callout(f"Machine {udi} · {modes[udi]}", "Smallest fix", ai4i_mod.sentence(row), tone="good")
st.dataframe(ok[ok.UDI == udi], hide_index=True, width="stretch")
