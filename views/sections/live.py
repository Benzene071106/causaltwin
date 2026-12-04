"""Live monitor: the twin follows the machine as data arrives, raises a plant-change alarm,
re-learns itself and re-checks the old fix."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin import live, simulator
from ctui import components as C
from ctui import data as D

TRUTH = simulator.truth_dict()
THR = json.loads((D.ROOT / "results" / "stale_fix.json").read_text())["summary"]["threshold_twin"]
STREAM = D.ROOT / "data" / "sim_machine.csv"

C.page_header("Data", "Live monitor",
              "The twin is learned once, then follows the machine step by step. Every equation predicts "
              "its next value; when one stops fitting, the plant has changed there. The twin then "
              "re-learns from new data, re-plans the smallest fix, and says whether the old fix still works.",
              badges=[("Continuous update", "accent")])


@st.cache_resource(show_spinner="Learning the first twin from steps 0–1500…")
def _start() -> live.LiveMonitor:
    """The first twin is the same for every visitor: learn it once per server, not per session
    (PCMCI takes seconds, and every visit to the Data page used to repeat it)."""
    df = pd.read_csv(STREAM, index_col="t")
    return live.LiveMonitor(df, TRUTH["variables"], TRUTH["kpi"],
                            TRUTH["actionable"] + [TRUTH["decoy"]], TRUTH["units"],
                            TRUTH["exogenous"], THR)


def new_monitor() -> live.LiveMonitor:
    return _start().fresh()


if "lv_mon" not in st.session_state:
    st.session_state.lv_mon = new_monitor()

b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
step = b1.button("Step +100", icon=":material/skip_next:", key="lv_step")
jump = b2.button("Step +500", icon=":material/fast_forward:", key="lv_jump")
reset = b3.button("Reset", icon=":material/restart_alt:", key="lv_reset")
play = b4.toggle("Play (100 steps every 2 s)", key="lv_play")
st.caption("Stream: the simulated machine from the Data tab (SIMULATED). Its coolant weakens at t = 2000; "
           "the monitor is not told when. Alarm threshold calibrated on 50 machines that never change.")

if reset:
    st.session_state.lv_mon = new_monitor()
if step or jump:
    with st.spinner("Updating the twin…"):
        st.session_state.lv_mon.advance(100 if step else 500)


def render():
    m: live.LiveMonitor = st.session_state.lv_mon
    status = m.status()
    s1, s2, s3 = st.columns(3)
    with s1:
        C.stat("Step", f"{m.t:,}", f"of {len(m.df):,}")
    with s2:
        tone = "good" if status == "monitoring" else "warn" if status.startswith("re-learning") else "accent"
        C.stat("Status", status, "plant-change alarm on every twin equation", tone=tone)
    with s3:
        C.stat("Failure risk now", f"{100 * m.risk():.1f}%", "mean over the last 200 steps")

    C.callout("Current fix" + (" (re-planned)" if len(m.plans) > 1 else ""), m.plan.sentence,
              f"Learned from steps {m.plan.t_learned[0]:,}–{m.plan.t_learned[1]:,}.",
              tone="good" if len(m.plans) > 1 or m.alarm is None else "warn")

    k = m.df[m.kpi].iloc[:m.t]
    fig = go.Figure(go.Scatter(x=k.index, y=k.to_numpy(), mode="lines", name=D.pretty(m.kpi),
                               line=dict(width=1)))
    fig.add_vrect(x0=0, x1=m.train, opacity=0.08, line_width=0, fillcolor="#7c8cff",
                  annotation_text="learned", annotation_position="top left")
    if m.alarm:
        fig.add_vline(x=m.alarm["t"], line_dash="dash", line_color="#f5a524",
                      annotation_text="alarm", annotation_position="top right")
    if len(m.plans) > 1:
        a, b = m.plans[-1].t_learned
        fig.add_vrect(x0=a, x1=b, opacity=0.08, line_width=0, fillcolor="#22c55e",
                      annotation_text="re-learned", annotation_position="top left")
    fig.update_layout(xaxis_title="step", yaxis_title=D.pretty(m.kpi), showlegend=False)
    C.chart(fig, height=260, key="lv_kpi")

    stt = m.stats()
    if len(stt):
        g = go.Figure()
        for c in stt.columns:
            g.add_trace(go.Scatter(x=stt.index, y=stt[c], mode="lines", name=D.pretty(c), line=dict(width=1.5)))
        g.add_hline(y=m.threshold, line_dash="dot", annotation_text="alarm threshold")
        g.update_layout(xaxis_title="step", yaxis_title="misfit of each twin equation")
        C.chart(g, height=260, legend_bottom=True, key="lv_stat")
    else:
        C.empty(f"The alarm statistic starts after {m.window} monitored steps. Press Step.")

    C.section("Log")
    rows = []
    for e in reversed(m.log):
        tone = {"alarm": "warn", "replanned": "good"}.get(e["kind"], "")
        extra = ""
        if e.get("links_gained") or e.get("links_lost"):
            extra = ("new links: " + ", ".join(f"{D.pretty(s)}→{D.pretty(t)}" for s, t in e["links_gained"])
                     if e["links_gained"] else "") + \
                    (("; lost: " if e["links_gained"] else "lost: ")
                     + ", ".join(f"{D.pretty(s)}→{D.pretty(t)}" for s, t in e["links_lost"])
                     if e["links_lost"] else "")
        rows.append((tone, f"t = {e['t']:,}: {e['text']}", extra, e["kind"]))
    C.ledger(rows)
    if m.done:
        st.caption("End of the recorded stream. Press Reset to replay.")


# Auto-refresh only while there is stream left: a finished stream with Play left on used to
# re-render every 2 s for as long as the tab stayed open, on a server with 0.1 CPU.
_playing = play and not st.session_state.lv_mon.done


@st.fragment(run_every=2 if _playing else None)
def live_view():
    m = st.session_state.lv_mon
    if _playing and not m.done:
        m.advance(100)
        if m.done:
            st.rerun()   # full rerun: the timer stops
    render()


live_view()
