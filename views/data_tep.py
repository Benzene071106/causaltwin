"""Tennessee Eastman: root-cause ranking on an industrial benchmark."""
import pandas as pd
import plotly.express as px
import streamlit as st

from ctui import components as C
from ctui import data as D

T = D.load_json("tep.json")
LBL = T["labels"]
test = T["splits"]["test"]

C.page_header("Data", "Tennessee Eastman",
              f"The standard benchmark for fault diagnosis in process plants: a simulator of a real Eastman "
              f"Chemical plant (Downs & Vogel 1993; closed-loop data by Russell, Chiang & Braatz 2000). "
              f"**{T['variables']} sensors and valves**, one sample every 3 minutes. It is not our simulator, "
              f"and it is not real plant data.",
              badges=[("Industrial benchmark", "accent"), (f"{test['faults']} faults tested", "")])

C.section("Task: which of the 52 variables is the root cause?",
          f"CausalTwin learns the causal graph from {T['normal_samples']} samples of normal operation "
          f"({T['discovery_runtime_s']:.0f} s, PCMCI+ with same-sample links), fits one equation per variable, "
          "and ranks variables by how badly **their own** equation breaks. Symptoms downstream still follow "
          "their equations, because their causes explain them.")
names = {"loudest": "Loudest symptom (largest deviation)", "first_alarm": "First alarm",
         "causal": "CausalTwin (largest mechanism break)"}
c1, c2 = st.columns([2, 3], gap="large")
with c1:
    summ = pd.DataFrame([{"method": names[m], "root cause ranked #1": f"{v['top1']} / {test['faults']}",
                          "in top 3": f"{v['top3']} / {test['faults']}"}
                         for m, v in test["summary"].items()])
    st.dataframe(summ, hide_index=True, width="stretch")
    st.caption(f"Test files, first {T['window_minutes']} min after the fault. The ground truth "
               "(the variables at the equipment where each disturbance enters) was committed to "
               "git before any run. The method was chosen on the separate training files. "
               "Result: CausalTwin beats the loudest-symptom rule and ties the first-alarm rule.")
    W = D.load_json("tep_window_sensitivity.json")["windows"]
    C.callout("Honest limit", "Window sensitivity", "Test files, top 1 of 12: " + "; ".join(
        f"{int(w) * 3 // 60} h: CausalTwin {v['test']['causal']['top1']}, first alarm "
        f"{v['test']['first_alarm']['top1']}, loudest {v['test']['loudest']['top1']}"
        for w, v in W.items()) + ". First alarm is steadier; CausalTwin matches it only at 3 h.", tone="warn")
with c2:
    sc = T["showcase"]
    st.markdown("**Fault 7, C header pressure loss: the loudest symptom is not the cause**")
    for kind, label in (("raw_z", "Raw deviation from normal (σ): what an alarm panel sees"),
                        ("residual_z", "Mechanism break (σ): deviation from what its causes predict")):
        rows = [{"sample": t_, "σ": abs(y) if y is not None else None, "variable": LBL[v]}
                for v, ys in sc[kind].items() for t_, y in zip(sc["t"], ys)]
        figt = px.line(pd.DataFrame(rows), x="sample", y="σ", color="variable", title=label)
        figt.add_vline(x=160, line_dash="dash", annotation_text="fault starts")
        C.chart(figt, height=270, legend_bottom=True)
    st.caption("Top: reactor and separator pressure deviate most. Bottom: once each variable is "
               "compared with what its causes predict, the stream 4 feed valve shows the largest and most "
               "persistent break. That valve is where the fault enters.")

C.section("Every fault tested", "Rank of the true root cause among 52 variables; 1 is best.")
per = pd.DataFrame([{"fault": f"IDV {r['idv']}: {r['fault']}",
                     "CausalTwin rank": r["rank_causal"], "first alarm rank": r["rank_first_alarm"],
                     "loudest rank": r["rank_loudest"],
                     "CausalTwin top 3": ", ".join(LBL[v] for v in r["causal_top3"])}
                    for r in test["per_fault"]])
st.dataframe(per, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(c, format="%d") for c in
                            ["CausalTwin rank", "first alarm rank", "loudest rank"]})
st.caption("Misses are shown, not hidden. Faults 15 and 21 (a sticking or frozen valve) barely "
           "move the process in the first 3 hours: no method ranks the true cause in its top 10.")
