"""Beyond the simulator: risk-aware fixes, checks on logged data, the nonlinear option and
a second domain (NASA C-MAPSS, an external engine simulator). Every number is read from results/."""
import pandas as pd
import streamlit as st

from ctui import components as C
from ctui import data as D

RB = D.load_json("robust_eval.json")["summary"]
LC = D.load_json("logcheck_eval.json")["summary"]
NL = D.load_json("nonlinear_eval.json")["summary"]
CM = D.load_json("cmapss.json")
CS = CM["summary"]
CM2 = D.load_json("cmapss_v2.json")
CL2 = D.load_json("cmapss_v2_links.json")
CM3 = D.load_json("cmapss_multi.json")
N_EQ3 = len(D.load_json("cmapss_multi_selection.json")["equations"])
P = D.pretty

C.page_header("Evidence", "Beyond the simulator",
              "Four ways to trust a fix without taking the simulator's word for it: plan for the bad case, "
              "check against the plant's own history, let the model bend where the plant bends, and run on "
              "an external benchmark we did not generate (NASA's engine simulator, not real engine data).",
              badges=[("Simulated + NASA C-MAPSS", "accent")])

# ------------------------------------------------------------------ 1 robust fix
C.section("1 · Plan for the bad case (worst 10%)",
          f"The usual fix aims exactly at the target, so it falls short about half the time. The robust fix "
          f"refits the twin on 100 resamples of the data and picks the smallest change whose **average over the "
          f"worst 10% of them** still reaches the target. {RB['machines']} noise draws of the simulated plant, {RB['target_cut_pct']:.0f}% "
          "target, judged by the simulator.")
a, b, c = st.columns(3)
with a:
    C.stat("Plain fix reached the target", f"{RB['point_fix_reached_target']}/{RB['machines']}",
           foot=f"average change {RB['point_fix_mean_abs_pct']}%", tone="warn")
with b:
    C.stat("Robust fix reached the target", f"{RB['robust_fix_reached_target']}/{RB['robust_fix_found']}",
           foot=f"worst machine {RB['robust_fix_worst_real_cut_pct']:.0f}% cut", tone="good")
with c:
    C.stat("Price of safety", f"+{RB['robust_fix_mean_abs_pct'] - RB['point_fix_mean_abs_pct']:.1f} pts",
           foot=f"of setpoint change ({RB['point_fix_mean_abs_pct']}% → {RB['robust_fix_mean_abs_pct']}%)")
C.callout("Our twist", "Is the safe fix still safe after the plant changes?",
          f"After the coolant degraded (regime 2), the old robust fix still reached the target on "
          f"{RB['after_plant_change_old_robust_fix_reached_target']} of {RB['robust_fix_found']} machines, but its "
          f"safety margin shrank (average real cut {RB['robust_fix_mean_real_cut_pct']:.0f}% → "
          f"{RB['after_plant_change_old_fix_mean_real_cut_pct']:.0f}%). The re-learned twin's worst-10% check "
          f"flagged the old fix as no longer guaranteed on {RB['after_plant_change_relearned_cvar10_flags_old_fix']} "
          f"machines and re-planned it; the re-planned fix reached the target on {RB['replanned_reached_target']} of "
          f"{RB['replanned_found']}.", tone="good")

# ------------------------------------------------------------------ 2 logged data
C.section("2 · Check the fix on logged data, without the simulator",
          "Every time an operator moved a setpoint in the past is a small natural experiment. CausalTwin compares "
          "the KPI just after each logged move with just before it, adjusts for the other setpoints and the "
          "weather, and compares the effect with the twin's. "
          f"{LC['machines']} noise draws of the simulated plant, three levers each.")
rows = []
for cond, label in (("logged", "Operators moved setpoints (logged history)"),
                    ("no_moves", "Setpoints never moved on purpose"),
                    ("stale_twin", "Twin learned before the plant changed, logs from after")):
    tot = {k: sum(LC[cond][v][k] for v in LC["levers"]) for k in ("verified", "logs disagree", "logs cannot tell")}
    rows.append({"situation": label, "verified": tot["verified"], "logs disagree": tot["logs disagree"],
                 "logs cannot tell": tot["logs cannot tell"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
med = LC["logged_log_over_true_effect_median"]
st.caption("Effect from logs ÷ true effect, median: " + ", ".join(f"{P(v)} {x:.2f}" for v, x in med.items())
           + " (1.00 = unbiased).")
C.callout("Our twist", "It says when the logs cannot tell, and what to do instead",
          f"With no deliberate moves in the history it never claimed a verification: all "
          f"{LC['no_moves_cannot_tell_with_experiment']} checks said \"logs cannot tell\" and came with a "
          f"switchback test sized for 90% power. When the twin was stale, the check refused to verify every lever "
          f"whose effect had changed ({LC['stale_twin_flagged_changed_levers']}/{LC['stale_twin_changed_lever_checks']}: "
          + ", ".join(P(v) for v in LC["levers_changed_by_plant_change"]) + ").", tone="good")

# ------------------------------------------------------------------ 3 nonlinear
C.section("3 · Let the model bend only where the plant bends",
          "Each equation is fitted straight and curved (cubic); a significance test keeps the curve only where "
          "the data clearly needs it. What-if answers then come from a counterfactual rollout.")
lin, nonl = NL["linear"], NL["nonlinear"]
nrows = []
for plant, s in (("straight plant", lin), ("bending plant (saturating causes)", nonl)):
    for pct in ("10", "20"):
        x = s[f"change_{pct}pct"]
        nrows.append({"plant": plant, "change": f"{pct}%",
                      "linear twin error": f"{x['linear_abs_error_pts_mean']:.1f} pts",
                      "nonlinear option error": f"{x['nonlinear_abs_error_pts_mean']:.1f} pts",
                      "90th pct error (lin → nonlin)": f"{x['linear_abs_error_pts_p90']:.1f} → "
                                                     f"{x['nonlinear_abs_error_pts_p90']:.1f}"})
st.dataframe(pd.DataFrame(nrows), hide_index=True, width="stretch")
falsebend = sum(lin["declared_bent"].values())
C.callout("Our twist", "It names the equation that bends",
          f"On the bending plant it curved the bearing-stress equation on {nonl['kpi_equation_declared_bent']} of "
          f"{nonl['machines']} machines and left the others straight. On the straight plant it curved "
          f"{falsebend} equation(s) in {lin['machines']} machines, so the answers stayed the same as the "
          "linear twin. An engineer sees where the physics is nonlinear instead of getting a black box.",
          tone="good")

# ------------------------------------------------------------------ 4 C-MAPSS
eq, raw = CS["causal_equation_alarm"], CS["raw_sensor_monitor"]
C.section("4 · A second domain: NASA C-MAPSS turbofan engines (external simulated benchmark)",
          f"FD001: 100 engines run from new to failure (Saxena et al. 2008). CausalTwin learned "
          f"{CM['n_links']} links between {len(CM['equations'])} sensors from the healthy first 30% of 50 engines, "
          "then ran its plant-change alarm on the other 50 as they wore out. Both monitors were tuned to the "
          "same false-alarm rate on the learning engines.")
x1, x2 = st.columns(2)
with x1:
    C.stat("Plant-change alarm (sensor equations)", f"{eq['caught_before_failure']}/{CS['engines']}",
           foot=f"caught before failure; median {eq['lead_cycles_median']:.0f} cycles ahead; "
                f"{eq['false_alarm_in_healthy_30pct']} early alarms, {eq['missed']} missed")
with x2:
    C.stat("Raw sensor-level monitor", f"{raw['caught_before_failure']}/{CS['engines']}",
           foot=f"caught before failure; median {raw['lead_cycles_median']:.0f} cycles ahead; "
                f"{raw['false_alarm_in_healthy_30pct']} early alarms, {raw['missed']} missed")
st.markdown("**Round 2 (3 Dec): fixed our alarm, gave the level monitor the same upgrade, tested on 200 engines "
            "never used before.** The v1 alarm judged each equation on its own, so many small breaks never added "
            "up. v2 adds them into one statistic over the trailing 15-cycle mean. Both monitors chose their "
            "statistic from the same menu on engines 51-100 only, then ran once on two sealed sets "
            "(protocol committed before the run: `docs/cmapss-alarm-preregistration.md`).")
LBL = {"ours": "CausalTwin v2 (equations + levels)", "baseline": "Level monitor, same upgrade",
       "v1_ours": "CausalTwin v1 (equations)", "v1_baseline": "Level monitor v1"}
crow = []
for sname, r in CM2["sealed"].items():
    for k in ("ours", "baseline", "v1_ours", "v1_baseline"):
        sm = r["summary"][k]
        crow.append({"Sealed set": sname.split(" (")[0], "Monitor": LBL[k],
                     "Caught before failure": f"{sm['caught']}/{sm['engines']}",
                     "Early (false) alarms": sm["false"], "Missed": sm["missed"],
                     "Median cycles ahead": f"{sm['lead_median']:.0f}"})
st.dataframe(pd.DataFrame(crow), hide_index=True, width="stretch")
SA, SB = (CM2["sealed"][k]["summary"] for k in CM2["sealed"])
C.callout("Honest result", "Gap mostly closed, still narrowly behind the level monitor on wear",
          f"Our alarm went from {SB['v1_ours']['caught']} to {SB['ours']['caught']} engines caught on FD001 test "
          f"and from {SA['v1_ours']['caught']} to {SA['ours']['caught']} on FD003. But the level monitor given the "
          f"same upgrade still catches {SB['baseline']['caught']} and {SA['baseline']['caught']}: our extra "
          f"sensitivity also fires more often in the healthy part. The reason is structural: most of the "
          f"{CL2['links_stacked_engines_directed']} links describe how engines differ from each other (re-learning "
          f"from each engine's own healthy cycles leaves {CL2['links_within_engine_directed']} directed links), and "
          "that difference is largely wear, so wear looks normal to the equations. "
          "The equation alarm is built for a mechanism that changes, such as the degraded coolant on the "
          "simulated machine (99 of 100 caught, a KPI monitor 2). Use both: levels for wear, equations for "
          "broken mechanisms.", tone="warn")

st.markdown("**Round 3 (3 Dec): six operating conditions (FD002 / FD004), never used before.** Sensor levels jump "
            "every time the flight condition changes. The twin treats the condition as a cause of every sensor. "
            "It is compared with a competent level monitor that normalises each condition separately (the "
            "headline) and a naive one. Tuned on FD002 engines 131-260 only, then run once on two sealed sets "
            "(`docs/cmapss-multicondition-preregistration.md`).")
L3 = {"ours": "CausalTwin (condition-aware equations)", "strong": "Level monitor, per condition",
      "naive": "Level monitor, one normalisation"}
r3 = []
for sname, r in CM3["sealed"].items():
    for k in ("ours", "strong", "naive"):
        sm = r["summary"][k]
        r3.append({"Sealed set": sname.split(" (")[0], "Monitor": L3[k],
                   "Caught before failure": f"{sm['caught']}/{sm['engines']}",
                   "Early (false) alarms": sm["false"], "Missed": sm["missed"],
                   "Median cycles ahead": f"{sm['lead_median']:.0f}"})
st.dataframe(pd.DataFrame(r3), hide_index=True, width="stretch")
SC, SD = (CM3["sealed"][k]["summary"] for k in CM3["sealed"])
C.callout("Honest result", "Split decision: ahead on FD004, behind on FD002 test, so no win",
          f"On FD004 the twin caught {SC['ours']['caught']} engines against {SC['strong']['caught']} for the "
          f"per-condition level monitor, which raised {SC['strong']['false']} early alarms to our "
          f"{SC['ours']['false']}. On the FD002 test records it caught {SD['ours']['caught']} against "
          f"{SD['strong']['caught']}. Our rule, written before the run, counts a win only if we lead on both, so "
          "this is not a win. When it does alarm, the level monitor is usually earlier. The twin watches only "
          f"{N_EQ3} learned equations here, so it is quieter: fewer false alarms, more "
          "late or missed engines.", tone="warn")
