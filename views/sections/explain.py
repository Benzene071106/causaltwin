"""Confidence & explanation: one failure explained counterfactually, link confidence, why each lever."""
import pandas as pd
import plotly.express as px
import streamlit as st

from causaltwin import twin
from causaltwin.viz import NEG_COLOR, POS_COLOR
from ctui import components as C
from ctui import data as D

df, truth, disc, dyn, recj = D.load()
KPI = truth["kpi"]
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
dreg = disc["regimes"][R]

C.page_header("Trust", "Explain a failure",
              "Why did this failure happen, and what would have prevented it? The twin replays history "
              "with one change made 20 steps earlier (abduction, action, prediction), and the simulator "
              "says whether it really would have been avoided.",
              badges=[(D.REGIME_SHORT[R], "accent")])

t0 = truth["regimes"][R]["t_start"]
fails = [i for i, f in enumerate(seg["failure"].to_numpy()) if f == 1 and i >= 40]
with st.container(border=True):
    pos = st.selectbox("Failure event", fails[::-1], format_func=lambda i: f"t = {t0 + i}",
                       help="Most recent first", key=f"cf_{R}")
with st.spinner("Replaying history and checking each change in the simulator…"):
    ex = D.explain_one(R, pos)
C.callout(f"Failure at t = {ex['t_abs']}", "Counterfactual explanation", ex["sentence"])

cA, cB = st.columns([1, 1], gap="large")
with cA:
    b = ex["actions"][0]
    wdf = pd.DataFrame({"t": ex["window"]["t"] * 2,
                        "bearing stress": ex["window"]["observed"] + ex["window"]["counterfactual"],
                        "history": ["what happened"] * len(ex["window"]["t"]) +
                                   [f"had {D.pretty(b['variable'])} been {abs(b['pct']):.0f}% "
                                    f"{'lower' if b['pct'] < 0 else 'higher'}"] * len(ex["window"]["t"])})
    figc = px.line(wdf, x="t", y="bearing stress", color="history", title="What happened vs. what would have",
                   color_discrete_sequence=[NEG_COLOR, POS_COLOR])
    figc.add_vline(x=ex["t_abs"], line_dash="dash", annotation_text="failure")
    figc.add_vline(x=ex["t_abs"] - 20, line_dash="dot", annotation_text="change made")
    C.chart(figc, height=320, legend_bottom=True)
with cB:
    st.dataframe(pd.DataFrame([{"change 20 steps earlier": f"{D.pretty(a['variable'])} {a['pct']:+.0f}%",
                                "twin: chance avoided": f"{100 * a['p_avoided']:.0f}%",
                                "simulator: avoided?": "yes" if a["actually_avoided"] else "no"}
                               for a in ex["actions"]]), hide_index=True, width="stretch")
    CF = D.load_json("counterfactual.json")
    sl = CF["summary"]["load"]
    st.caption(f"Each answer is a probability, so single cases can go either way. Checked on all "
               f"{sl['failures']} failures of regime 1 after its first 100 steps (the replay needs that much "
               f"history; the period has {D.n_failures(0)} in total), with the same noise: for 'load −10%' the twin "
               f"predicted {100 * sl['mean_predicted_p_avoided']:.0f}% avoided on average and "
               f"{100 * sl['actually_avoided_rate']:.0f}% were; when it said 80–100%, "
               f"{100 * CF['calibration_load'][-1]['actual']:.0f}% were. Method: abduction, "
               "action, prediction on the fitted twin (Pearl).")

st.divider()
C.section("How sure is the graph?",
          f"How often each link is found across {disc['bootstrap_samples']} bootstrap resamples. Links above "
          "90% are trusted and used by the twin.")
conf = pd.DataFrame([e for e in dreg["bootstrap_confidence"] if not e["self_lag"]])
conf["link"] = (conf["source"].map(D.pretty) + " → " + conf["target"].map(D.pretty)
                + " (lag " + conf["lag"].astype(str) + ")")
tset = {(e["source"], e["target"], e["lag"]) for e in truth["regimes"][R]["edges"]}
conf["in ground truth"] = [("yes" if (a, b_, c) in tset else "no")
                           for a, b_, c in zip(conf.source, conf.target, conf.lag)]
top = conf.sort_values("confidence", ascending=False).head(18)
fig = px.bar(top[::-1], x="confidence", y="link", orientation="h", color="in ground truth",
             color_discrete_map={"yes": POS_COLOR, "no": "#454C5A"})
fig.add_vline(x=0.9, line_dash="dash", annotation_text="trusted ≥ 90%", annotation_position="bottom left")
fig.update_layout(yaxis_title=None, bargap=0.3)
C.chart(fig, height=540, legend_bottom=True)

C.section("Why each setpoint matters (or doesn't)", "The causal paths from each lever to the KPI in the "
          "fitted twin.")
with st.container(border=True):
    for v in D.candidates():
        badge = (":green[:material/check_circle:]" if abs(twin.total_effect(scm, v, KPI)) > 0.05
                 else ":gray[:material/block:]")
        st.markdown(f"{badge} {twin.explain(scm, v, KPI)}")
