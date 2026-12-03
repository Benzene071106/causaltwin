"""Next-best experiment: when the data cannot decide, design the smallest safe test."""
import pandas as pd
import plotly.express as px
import streamlit as st

from causaltwin.viz import NEG_COLOR, POS_COLOR
from ctui import components as C
from ctui import data as D

df, truth, disc, dyn, recj = D.load()
KPI = truth["kpi"]
X = D.load_json("experiment.json")

C.page_header("Trust", "Next experiment",
              "Observational data has a blind spot: a cause nobody measures. When the twin could be wrong, "
              "CausalTwin designs the smallest safe on/off test for each lever, sized for 90% power, and "
              "decides which test to run next.",
              badges=[(f"Hidden: {D.pretty(X['hidden_variable'])}", "warn"), ("Simulated plant", "")])

C.section("When the data cannot decide",
          f"Here we **hide {D.pretty(X['hidden_variable'])}** from the engine. The fan then looks like a cause of "
          f"{D.pretty(KPI)} (link found: fan current → motor temp), and the twin is wrong. Instead of trusting "
          "it, CausalTwin switches each change on and off in alternating blocks, sized from the noise in past "
          "data. The test is run on the simulated plant with fresh noise.")
e1, e2, e3 = st.columns(3)
e1.metric("Real cut, twin with hidden confounder", f"{100 * X['before']['real_cut']:.0f}%",
          border=True, help=X["before"]["sentence"])
e2.metric("After the test drops the fan link", f"{100 * X['after_dropping_refuted_links']['real_cut']:.0f}%",
          border=True, help=X["after_dropping_refuted_links"]["sentence"])
e3.metric("After using the measured effect sizes", f"{100 * X['after']['real_cut']:.0f}%",
          border=True, help=X["after"]["sentence"])
st.caption("Target: a 50% cut in failure probability. 'Real cut' = the cut measured when the "
           "recommendation is applied to the simulated plant.")

rows = []
for t in X["tests"]:
    pl, r = t["plan"], t["result"]
    if not r:
        rows.append({"lever": D.pretty(pl["variable"]), "test": f"needs more than {pl['max_steps']} steps",
                     "twin predicted": "—", "measured (95% interval)": "—", "verdict": "not tested",
                     "same verdict in 50 reruns": "—"})
        continue
    c = pl["chosen"]
    rep_ = X["repeatability_50_seeds"].get(pl["variable"], {})
    rows.append({"lever": D.pretty(pl["variable"]),
                 "test": f"{c['pct']:+.0f}%, {c['cycles']} on/off cycles ({c['steps']} steps)",
                 "twin predicted": f"{r['predicted']:+.2f}",
                 "measured (95% interval)": f"{r['estimate']:+.2f} ({r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f})",
                 "verdict": r["verdict"],
                 "same verdict in 50 reruns": f"{rep_.get(r['verdict'], 0)} / 50"})
C.section("Test plan and results")
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption(f"Change in {D.pretty(KPI)} (index units). Each test is sized to detect an effect two "
           "thirds as large as the twin predicts, because a twin with a hidden confounder can "
           "overestimate. The tests also correct the size: load works, but less than the twin "
           f"thought, so the recommendation moves from {X['before']['pct']:+.1f}% to "
           f"{X['after']['pct']:+.1f}% {D.pretty(X['after']['variable'])}.")
SX = D.load_json("stress_experiment.json")["summary"]
dv, rv = SX["decoy_verdicts"], SX["real_lever_verdicts"]
st.warning(
    f"**Stress test on {SX['machines']} noise draws of the plant: this example is a favourable case.** "
    f"The decoy test said *no effect* on {dv['no effect']} machines, *inconclusive* on "
    f"{dv['inconclusive']}, and never confirmed the decoy ({dv['confirmed']} / {SX['machines']}). "
    f"Real-lever tests were right {rv['confirmed']} times and wrong "
    f"{rv['no effect'] + rv['opposite']} times. But the average real cut only improved from "
    f"{100 * SX['mean_real_cut_before']:.0f}% to {100 * SX['mean_real_cut_after']:.0f}%: the "
    "tests are sized to *detect* an effect, not to *measure* its size precisely. Use the "
    "experiment to rule out a false lever, not as a guaranteed better fix.",
    icon=":material/science:")

st.divider()
XC = D.load_json("experiment_curve.json")["summary"]
C.section("Which test next? Spend plant time where it changes the decision",
          "Tests cost plant time, so the order matters. CausalTwin tests the lever its current fix is built "
          "on, because that lever's effect size decides whether the fix hits the target, and moves to the "
          f"runner-up once it is precise. After each round of {XC['steps_per_round']} steps it updates its "
          f"belief and re-plans. Same budget, {XC['machines']} noise draws of the simulated plant with the confounder "
          "hidden. Lower is better.")
gaps = XC["mean_gap_to_target_pts_by_round"]
long = pd.DataFrame([{"plant steps spent on tests": r * XC["steps_per_round"], "policy": p,
                      "gap to 50% target (pts)": g}
                     for p, gs in gaps.items() for r, g in enumerate(gs)])
fg = px.line(long, x="plant steps spent on tests", y="gap to 50% target (pts)", color="policy", markers=True,
             color_discrete_map={"decision-focused": POS_COLOR, "round-robin": "#7A8396",
                                 "random": "#454C5A", "no experiments": NEG_COLOR})
C.chart(fg, height=380, legend_bottom=True)
rr = XC["decision_focused_vs_round-robin"]
st.caption(
    f"Gap = |real cut − 50%| when the re-planned fix is applied to the machine's simulator, "
    f"averaged over machines. Averaged over rounds 1–10: decision-focused "
    f"{XC['mean_gap_rounds_1_to_10_pts']['decision-focused']:.1f} pts, round-robin "
    f"{XC['mean_gap_rounds_1_to_10_pts']['round-robin']:.1f}, random "
    f"{XC['mean_gap_rounds_1_to_10_pts']['random']:.1f}, none "
    f"{XC['mean_gap_rounds_1_to_10_pts']['no experiments']:.1f}; better than round-robin on "
    f"{rr['better_worse_tied'][0]} of {XC['machines']} machines (Wilcoxon p = "
    f"{rr['wilcoxon_p']:.4f}). Honest limits: the curve is not smooth, "
    f"{XC['rounds_to_stay_within_5pts']['decision-focused']['never']} machines never settle "
    f"within 5 points in 6,000 steps, and this policy almost never tests the decoy, because "
    f"the decoy never carries the fix. Ruling the decoy out is the job of the screening tests above.")
