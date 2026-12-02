"""Intervention recommendation engine: the smallest fix that reaches a target."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin import twin
from ctui import components as C
from ctui import data as D
from ctui import theme

df, truth, disc, dyn, recj = D.load()
UNITS = truth["units"]
R = D.regime()
rreg = recj["regimes"][R]

C.page_header("Decide", "Smallest fix",
              "Set a target cut in failure probability. The engine searches every actionable setpoint "
              "within ±30% and returns the smallest change that reaches it, with a 90% range, then tries "
              "several setpoints together. If nothing reaches the target, it says so: call maintenance.",
              badges=[(D.REGIME_SHORT[R], "accent")])

with st.container(border=True):
    target = st.slider("Target: cut failure probability by", 10, 80, 50, 5, format="%d%%")
with st.spinner("Searching for the smallest fix…"):
    rec = D.cached_fix(R, target)
best = next((r for r in rec if r["fix"]), None)

C.section("Recommendation")
if best:
    iv = D.cached_interval(R, best["variable"], best["fix"]["pct"])
    C.callout(f"Target: {target}% cut", twin.sentence(rec, UNITS),
              f"Uncertainty: the cut in failure probability is **{100 * iv['low']:.0f}–"
              f"{100 * iv['high']:.0f}%** in 90% of {iv['B']} refits of the twin on resampled data "
              f"(block bootstrap).", tone="good")
plan = D.cached_plan(R, target)
if not best:
    kind = plan["plan"]["kind"]
    C.callout(f"Target: {target}% cut",
              "Change several setpoints together" if kind == "combined" else "Call maintenance",
              plan["sentence"], tone="warn" if kind == "combined" else "bad")

C.section("Several setpoints at once",
          "Every setpoint moves by the same smallest %, each in the direction that lowers the risk. Use it "
          "when one setpoint cannot reach the target, or when several small moves are easier than one big one.")
crows = []
for c in plan["combos"]:
    f = c["fix"]
    crows.append({
        "setpoints": " + ".join(D.pretty(v) for v in c["levers"]),
        "change each": (", ".join(f"{D.pretty(v)} {p:+.1f}%" for v, p in f["moves"].items())
                        if f else "not reachable within ±30%"),
        "largest single move": f"{f['pct_each']:.1f}%" if f else "—",
        "failure prob after": f"{100 * f['p_fail_after']:.1f}%" if f else "—",
        "best possible at ±30% each": f"{100 * c['rel_reduction_at_max_change']:.0f}% lower",
    })
if crows:
    st.dataframe(pd.DataFrame(crows), hide_index=True, width="stretch")
    if best and plan["plan"]["gentler"]:
        st.caption(f":material/call_split: {plan['sentence']}")
else:
    C.empty("Only one setpoint moves the failure risk here, so there is nothing to combine.")

C.section("Every option", "Smallest change per setpoint, and the most each can do at ±30%.")
rows = []
for r in rec:
    f = r["fix"]
    rows.append({
        "setpoint": D.pretty(r["variable"]),
        "smallest change that reaches target": D.pct_label(r["variable"], f["pct"]) if f else "not reachable within ±30%",
        "failure prob after": f"{100 * f['p_fail_after']:.1f}%" if f else "—",
        "best possible at ±30%": f"{100 * r['rel_reduction_at_max_change']:.0f}% lower",
    })
o1, o2 = st.container(), st.container()
with o1:
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with o2:
    vals = [(D.pretty(r["variable"]), 100 * r["rel_reduction_at_max_change"]) for r in rec]
    vals.sort(key=lambda x: x[1])
    fig = go.Figure(go.Bar(x=[v for _, v in vals], y=[n for n, _ in vals], orientation="h",
                           marker_color=[theme.ACCENT if v >= target else "#475569" for _, v in vals],
                           hovertemplate="%{y}: %{x:.0f}% lower at ±30%<extra></extra>"))
    fig.add_vline(x=target, line_dash="dash", annotation_text=f"target {target}%")
    fig.update_layout(title="Best possible cut at ±30%", xaxis_title="% lower failure probability", bargap=0.4)
    C.chart(fig, height=90 + 50 * len(vals))

C.section("Checked against the simulator",
          "Recommendation applied to the real simulated machine, same noise. Precomputed for the 50% target.")
if target == 50:
    chk = pd.DataFrame(rreg["simulator_check"])
    chk["predicted"] = [f"{100 * p:.1f}%  ({100 * lo:.0f}–{100 * hi:.0f}%)"
                        for p, (lo, hi) in zip(chk["predicted_rel_reduction"], chk["interval_90"])]
    chk["simulator"] = (100 * chk["simulated_rel_reduction"]).round(1).astype(str) + "%"
    chk["setpoint"] = chk["variable"].map(D.pretty)
    chk["change"] = chk["pct"].map(lambda x: f"{x:+.1f}%")
    chk["inside 90% range"] = chk["simulated_inside_interval"].map({True: "yes", False: "no"})
    st.dataframe(chk[["setpoint", "change", "predicted", "simulator", "inside 90% range"]],
                 hide_index=True, width="stretch")
else:
    C.empty(f"The simulator check is precomputed for a **50%** target. You picked {target}%; set the "
            "slider to 50% to see it.")
