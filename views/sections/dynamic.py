"""Dynamic causal graph over sliding windows, and the plant-change alarm."""
import pandas as pd
import plotly.express as px
import streamlit as st

from ctui import components as C
from ctui import data as D

df, truth, disc, dyn, recj = D.load()
KPI = truth["kpi"]

C.page_header("Causal engine", "Dynamic graph & change alarm",
              "The graph is re-learned on sliding windows, so it updates as the machine changes. A "
              "per-equation monitor raises an alarm when a mechanism changes and re-checks every fix "
              "the twin had offered.",
              badges=[(f"{len(dyn['windows'])} windows · 600 samples", "")])

# ---------------------------------------------------------------- window explorer
C.section("Graph by time window", "Only links found in this window *and* a neighbouring one are shown, "
          "which filters out one-off flickers.")
wins = dyn["windows"]
labels = [f"t {w['t_start']}–{w['t_end']}" for w in wins]
with st.container(border=True):
    i = st.select_slider("Time window (600 samples, step 200)", options=list(range(len(wins))),
                         value=len(wins) // 2, format_func=lambda k: labels[k])
w = wins[i]
pers = {tuple(k) for k in w["persistent"]}
pc = {(e["source"], e["target"], e["lag"]): e["partial_corr"] for e in w["edges"]}
ed = [{"source": s, "target": t, "lag": l, "weight": pc.get((s, t, l), 0.0)} for s, t, l in pers]
new = {("spindle_speed", "motor_temp")}
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    C.chart(D.cached_graph(sorted(ed, key=lambda e: (e["source"], e["target"], e["lag"])),
                           f"Window {labels[i]} ({D.pretty(w['regime']).replace('regime', 'period')})",
                           highlight=tuple(sorted(new))), height=460)
    C.graph_legend()
with c2:
    if "score_persistent" in w:
        sp = w["score_persistent"]
        st.metric("Precision / recall vs. truth", f"{sp['precision']:.2f} / {sp['recall']:.2f}", border=True)
    else:
        st.metric("Precision / recall vs. truth", "window spans the change", border=True)
    has_new = ("spindle_speed", "motor_temp", 1) in pers
    if has_new:
        C.callout("New link detected", "spindle speed → motor temp",
                  "This link does not exist before t = 2000. The graph picked it up from the data.",
                  tone="warn")
    else:
        C.callout("No change in this window", "No spindle speed → motor temp link",
                  "Move the window past t = 2000 to see the new mechanism appear.")
    st.caption(f"All {len(wins)} windows precomputed in {dyn['runtime_s']} s.")

focus = [("coolant_flow", "motor_temp", 1), ("spindle_speed", "motor_temp", 1),
         (truth["decoy"], KPI, 1), ("vibration", KPI, 1), ("motor_temp", KPI, 1)]
rows = []
for w2 in wins:
    m = {(e["source"], e["target"], e["lag"]): e["partial_corr"] for e in w2["edges"]}
    for k in focus:
        rows.append({"t (window centre)": (w2["t_start"] + w2["t_end"]) // 2,
                     "link": f"{D.pretty(k[0])} → {D.pretty(k[1])}", "strength": m.get(k, 0.0)})
fig = px.line(pd.DataFrame(rows), x="t (window centre)", y="strength", color="link", markers=True,
              title="Link strength over time (partial correlation, 0 = absent)",
              color_discrete_sequence=["#E8702F", "#F5B54A", "#5B6475", "#3F95EE", "#34D399"])
fig.add_vline(x=dyn["regime_change_t"], line_dash="dash", annotation_text="plant change")
fig.add_vrect(x0=wins[i]["t_start"], x1=wins[i]["t_end"], fillcolor="rgba(99,102,241,0.08)", line_width=0)
C.chart(fig, height=360, legend_bottom=True)

# ---------------------------------------------------------------- alarm
st.divider()
SF = D.load_json("stale_fix.json")["summary"]
ta, ka = SF["twin_alarm"], SF["kpi_alarm"]
C.section("Plant-change alarm: is yesterday's fix still good?",
          "Every equation of the twin predicts its variable one step ahead. When a mechanism changes, only "
          "the equations that changed start to miss, so the alarm also says **where** the plant changed. "
          "After an alarm the twin re-learns from the next 800 steps and re-checks every fix it had offered. "
          f"{SF['changing_machines']} noise draws of the simulated plant change at t = 2000; the threshold was set on "
          "50 other machines that never change.")
a1, a2, a3 = st.columns(3)
a1.metric("Change caught", f"{ta['detected_after_change']} / {SF['changing_machines']}", border=True,
          help=f"Median {ta['delay_steps_median']:.0f} steps after the change (90% within "
               f"{ta['delay_steps_p90']:.0f}). A monitor on the KPI itself caught "
               f"{ka['detected_after_change']} / {SF['changing_machines']}.")
a2.metric("Changed mechanism named correctly",
          f"{SF['equation_blamed'].get('motor_temp', 0)} / {SF['changing_machines']}", border=True,
          help="Both changes enter the motor-temperature equation (coolant weaker, spindle "
               "speed now heats the motor).")
a3.metric("False alarms, machines that never change",
          f"{ta['false_alarm_unchanged_machines']} / {SF['unchanged_machines']}", border=True,
          help="Over 2,000 monitored steps each.")
bl = SF["by_lever"]
st.dataframe(pd.DataFrame([{
    "fix offered before the change": f"{D.pretty(v)} {b['pct_change_mean']:+.1f}% (avg)",
    "old twin promised": f"{b['old_twin_said_pct_mean']:.0f}%",
    "real cut after the change": f"{b['real_cut_after_change_pct_mean']:.0f}%",
    "re-learned twin says": f"{b['new_twin_says_pct_mean']:.0f}%"} for v, b in bl.items()]),
    hide_index=True, width="stretch")
st.caption(
    f"The coolant fix goes stale (promised {bl['coolant_flow']['old_twin_said_pct_mean']:.0f}%, "
    f"delivers {bl['coolant_flow']['real_cut_after_change_pct_mean']:.0f}%), and the re-learned "
    f"twin knows it. Its error on the old fixes drops from "
    f"{SF['old_twin_abs_error_on_old_options_pts']:.0f} to "
    f"{SF['new_twin_abs_error_on_old_options_pts']:.0f} points. Honest limits: the fix "
    f"actually deployed (load) stayed valid here ({SF['old_fix_real_cut_after_change_pct_mean']:.0f}% "
    f"real cut). The re-planned fix (spindle speed) is a smaller change "
    f"({SF['new_fix_pct_mean_abs']:.1f}% vs. {SF['old_fix_pct_mean_abs']:.1f}%) but, learned "
    f"from only 800 steps, lands further from the 50% target on average "
    f"({SF['new_fix_abs_gap_to_target_pts_mean']:.1f} vs. "
    f"{SF['old_fix_abs_gap_to_target_pts_mean']:.1f} pts).")
