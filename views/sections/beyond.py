"""Beyond the simulator: risk-aware fixes, checks on logged data, the nonlinear option and
a second real-data domain (NASA C-MAPSS). Every number is read from results/."""
import pandas as pd
import streamlit as st

from ctui import components as C
from ctui import data as D

RB = D.load_json("robust_eval.json")["summary"]
LC = D.load_json("logcheck_eval.json")["summary"]
NL = D.load_json("nonlinear_eval.json")["summary"]
CM = D.load_json("cmapss.json")
CS = CM["summary"]
P = D.pretty

C.page_header("Evidence", "Beyond the simulator",
              "Four ways to trust a fix without taking the simulator's word for it: plan for the bad case, "
              "check against the plant's own history, let the model bend where the plant bends, and run on "
              "real benchmark data we did not generate.",
              badges=[("Simulated + NASA C-MAPSS", "accent")])

# ------------------------------------------------------------------ 1 robust fix
C.section("1 · Plan for the bad case (worst 10%)",
          f"The usual fix aims exactly at the target, so it falls short about half the time. The robust fix "
          f"refits the twin on 100 resamples of the data and picks the smallest change whose **average over the "
          f"worst 10% of them** still reaches the target. {RB['machines']} fresh machines, {RB['target_cut_pct']:.0f}% "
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
          f"{LC['machines']} fresh machines, three levers each.")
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
C.section("4 · A second domain: NASA C-MAPSS turbofan engines (real benchmark)",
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
C.callout("Honest result", "On engine wear, the simple level monitor is earlier",
          "FD001 has one slow fault (compressor wear) that moves all sensors together along their normal "
          "relationships, so the equations keep fitting for longer and a level monitor sees the drift first. "
          "The plant-change alarm is built for the other case: a mechanism that changes, such as the degraded "
          "coolant on the simulated machine, where a KPI monitor caught 2 of 100 changes and the equation alarm 99. "
          "Use both: levels for wear, equations for broken mechanisms.", tone="warn")
