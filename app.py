"""CausalTwin Streamlit app. One tab per expected output in problem SNH-AI-01.

Heavy work (PCMCI, bootstrap, sliding windows) is precomputed by scripts/ into
results/. The app fits the small linear twin and answers what-if questions live.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from causaltwin import simulator, twin
from causaltwin.viz import KPI_COLOR, NEG_COLOR, POS_COLOR, ROLE_COLOR, graph_figure

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CausalTwin", page_icon="🧭", layout="wide")


@st.cache_data
def load():
    df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
    truth = json.loads((ROOT / "data" / "truth.json").read_text())
    disc = json.loads((ROOT / "results" / "discovery.json").read_text())
    dyn = json.loads((ROOT / "results" / "dynamic.json").read_text())
    rec = json.loads((ROOT / "results" / "recommendations.json").read_text())
    return df, truth, disc, dyn, rec


@st.cache_data
def load_ai4i():
    from causaltwin import ai4i
    res = json.loads((ROOT / "results" / "ai4i.json").read_text())
    fixes = pd.read_csv(ROOT / "results" / "ai4i_fixes.csv")
    raw = ai4i.load(ROOT / "data" / "ai4i2020.csv")
    return res, fixes, raw


@st.cache_resource
def fitted_twin(regime_idx: int):
    df, truth, disc, _, _ = load()
    reg, dreg = truth["regimes"][regime_idx], disc["regimes"][regime_idx]
    seg = df.iloc[reg["t_start"]:reg["t_end"]]
    edges = [(e["source"], e["target"], e["lag"]) for e in dreg["bootstrap_confidence"]
             if e["confidence"] >= 0.9]
    scm = twin.fit_scm(seg[truth["variables"]], edges)
    fm = twin.fit_failure(seg[truth["kpi"]], seg["failure"])
    return scm, fm, seg


@st.cache_data
def cached_fix(regime_idx: int, target_pct: int):
    """Smallest-fix search is the slowest live step; cache it per regime and target."""
    scm_, fm_, seg_ = fitted_twin(regime_idx)
    _, truth_, _, _, _ = load()
    cands = truth_["actionable"] + [truth_["decoy"]]
    return twin.smallest_fix(scm_, fm_, seg_[truth_["kpi"]], truth_["kpi"], cands,
                             truth_["units"], target_rel_reduction=target_pct / 100)


df, truth, disc, dyn, recj = load()
V, KPI, UNITS = truth["variables"], truth["kpi"], truth["units"]
CANDIDATES = truth["actionable"] + [truth["decoy"]]
REGIME_LABELS = ["Regime 1: healthy coolant (t 0–2000)", "Regime 2: degraded coolant (t 2000–3000)"]


def pretty(v):
    return v.replace("_", " ")


def pct_label(v, pct):
    u = UNITS[v]
    phys = u["nominal"] * (1 + pct / 100)
    return f"{pct:+.1f}% ({u['nominal']:g} → {phys:.4g} {u['unit']})"


# ---------------------------------------------------------------- header
st.title("CausalTwin")
st.markdown(
    "**Why is this machine heading for failure, and what is the smallest change that stops it?** "
    "CausalTwin learns a cause-and-effect graph from sensor time series, separates true causes "
    "from sensors that only move with the failure, simulates interventions, and recommends the "
    "smallest fix.")
st.info("Tabs 1–5 use a **simulated** machine (`causaltwin/simulator.py`), so the true causal "
        "graph is known and every claim can be checked against it. Tab 6 also runs the twin on "
        "**real** data: AI4I 2020 from the UCI repository.", icon="🧪")

with st.sidebar:
    st.header("Settings")
    regime_idx = st.radio("Operating regime", [0, 1], format_func=lambda i: REGIME_LABELS[i])
    st.caption("The machine changes behaviour at t = 2000: the coolant loses half its effect "
               "and spindle speed starts heating the motor.")
    st.divider()
    st.markdown("**Legend**")
    for role, c in ROLE_COLOR.items():
        st.markdown(f"<span style='color:{c}'>●</span> {role}", unsafe_allow_html=True)
    st.markdown(f"<span style='color:{POS_COLOR}'>→</span> increases &nbsp; "
                f"<span style='color:{NEG_COLOR}'>→</span> decreases", unsafe_allow_html=True)

scm, fm, seg = fitted_twin(regime_idx)
dreg = disc["regimes"][regime_idx]
rreg = recj["regimes"][regime_idx]

tabs = st.tabs(["1 · Causal AI engine", "2 · Dynamic causal graph", "3 · What-if simulator",
                "4 · Intervention recommendation engine", "5 · Confidence & explanation",
                "6 · Demo data"])

# ---------------------------------------------------------------- 1 engine
with tabs[0]:
    st.subheader("Causal AI engine: causes, not correlations")
    kp = dreg["kpi_parents"]
    rows = []
    for v in [x for x in V if x != KPI]:
        name = f"{v} (decoy)" if v == truth["decoy"] else v
        rows.append({"sensor": name,
                     "truth": "cause" if v in kp["truth"] else "—",
                     "correlation": "cause" if v in kp["lagged_corr"] else "—",
                     "Granger": "cause" if v in kp["granger"] else "—",
                     "CausalTwin": "cause" if v in kp["pcmci"] else "—"})

    def _mark(col):
        return [("background-color: #FDE2D2" if (val == "cause") != (t == "cause") else "")
                for val, t in zip(col, pd.DataFrame(rows)["truth"])]

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(f"**Direct causes of `{KPI}`: three methods vs. the ground truth**")
        st.dataframe(pd.DataFrame(rows).style.apply(_mark, subset=["correlation", "Granger", "CausalTwin"]),
                     hide_index=True, width="stretch")
        st.caption("Shaded cells disagree with the ground truth.")
        st.markdown(
            f"Correlation and Granger both flag **`{truth['decoy']}`**, a fan that only spins up "
            f"when the shop floor is hot. Changing it would do nothing. CausalTwin conditions on "
            f"`{truth['confounder']}` and rejects it.")
    with c2:
        s, ss = dreg["pcmci_score"], dreg["stable_graph_score"]
        st.markdown("**Discovered graph vs. ground truth** (all lagged links)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{ss['precision']:.2f}", help="Edges found in ≥90% of bootstrap runs")
        m2.metric("Recall", f"{ss['recall']:.2f}")
        m3.metric("SHD", ss["shd_summary"], help="Structural Hamming distance, 0 = identical")
        st.caption(f"Single PCMCI run: precision {s['precision']:.2f}, recall {s['recall']:.2f}. "
                   f"Bootstrap-stable graph (≥90% of {disc['bootstrap_samples']} block resamples) "
                   f"shown above. α = {disc['alpha']}, max lag {disc['tau_max']}. "
                   f"PCMCI runtime {dreg['runtime_s']['pcmci']} s.")
    edges = [{"source": e["source"], "target": e["target"], "lag": e["lag"],
              "weight": scm.coefs.get((e["source"], e["target"], e["lag"]), 0.0),
              "confidence": e["confidence"]}
             for e in dreg["bootstrap_confidence"] if e["confidence"] >= 0.9 and not e["self_lag"]]
    st.plotly_chart(graph_figure(edges, truth, "Discovered causal graph (bootstrap-stable links)"),
                    width="stretch")

# ---------------------------------------------------------------- 2 dynamic
with tabs[1]:
    st.subheader("Dynamic causal graph: the graph updates as the machine changes")
    wins = dyn["windows"]
    labels = [f"t {w['t_start']}–{w['t_end']}" for w in wins]
    i = st.select_slider("Time window (600 samples, step 200)", options=list(range(len(wins))),
                         value=len(wins) // 2, format_func=lambda k: labels[k])
    w = wins[i]
    pers = {tuple(k) for k in w["persistent"]}
    pc = {(e["source"], e["target"], e["lag"]): e["partial_corr"] for e in w["edges"]}
    ed = [{"source": s, "target": t, "lag": l, "weight": pc.get((s, t, l), 0.0)} for s, t, l in pers]
    new = {("spindle_speed", "motor_temp")}
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(graph_figure(ed, truth, f"Window {labels[i]} ({w['regime']})",
                                     highlight=new), width="stretch")
    with c2:
        if "score_persistent" in w:
            sp = w["score_persistent"]
            st.metric("Precision / recall vs. truth", f"{sp['precision']:.2f} / {sp['recall']:.2f}")
        else:
            st.metric("Precision / recall vs. truth", "window spans the change")
        has_new = ("spindle_speed", "motor_temp", 1) in pers
        st.markdown(("🟠 **New link detected:** `spindle_speed → motor_temp`." if has_new else
                     "No `spindle_speed → motor_temp` link in this window."))
        st.caption("Only links found in this window *and* a neighbouring one are shown, "
                   "which filters out one-off flickers. "
                   f"All {len(wins)} windows precomputed in {dyn['runtime_s']} s.")
    focus = [("coolant_flow", "motor_temp", 1), ("spindle_speed", "motor_temp", 1),
             (truth["decoy"], KPI, 1), ("vibration", KPI, 1), ("motor_temp", KPI, 1)]
    rows = []
    for w2 in wins:
        m = {(e["source"], e["target"], e["lag"]): e["partial_corr"] for e in w2["edges"]}
        for k in focus:
            rows.append({"t (window centre)": (w2["t_start"] + w2["t_end"]) // 2,
                         "link": f"{k[0]} → {k[1]}", "strength": m.get(k, 0.0)})
    fig = px.line(pd.DataFrame(rows), x="t (window centre)", y="strength", color="link",
                  markers=True, title="Link strength over time (partial correlation, 0 = absent)",
                  color_discrete_sequence=["#D55E00", "#E69F00", "#999999", "#0072B2", "#009E73"])
    fig.add_vline(x=dyn["regime_change_t"], line_dash="dash", annotation_text="regime change")
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 3 what-if
with tabs[2]:
    st.subheader("What-if simulator: move a setpoint, see the failure risk")
    cols = st.columns(len(CANDIDATES))
    shifts_pct = {}
    for c, v in zip(cols, CANDIDATES):
        u = UNITS[v]
        shifts_pct[v] = c.slider(f"{pretty(v)} (%)", -30.0, 30.0, -10.0 if v == "load" else 0.0, 0.5,
                                 help=f"Nominal {u['nominal']:g} {u['unit']}",
                                 key=f"wi_{v}")
    shifts = {v: twin.to_model_delta(v, p, UNITS) for v, p in shifts_pct.items() if p != 0}
    r = twin.what_if(scm, fm, seg[KPI], KPI, shifts)
    m1, m2, m3 = st.columns(3)
    m1.metric("Failure probability now", f"{100 * r['p_fail_before']:.1f}%")
    m2.metric("After change", f"{100 * r['p_fail_after']:.1f}%",
              delta=f"{-100 * r['rel_reduction']:+.0f}% relative", delta_color="inverse")
    k = UNITS[KPI]
    m3.metric(f"{pretty(KPI)} shift", f"{r['kpi_shift'] * k['scale']:+.2f} {k['unit']}")
    contrib = pd.DataFrame([{"setpoint": v,
                             "effect on failure risk (pts)": 100 * twin.what_if(
                                 scm, fm, seg[KPI], KPI, {v: d})["abs_reduction"] * -1}
                            for v, d in shifts.items()])
    if not contrib.empty:
        st.plotly_chart(px.bar(contrib, x="setpoint", y="effect on failure risk (pts)",
                               color_discrete_sequence=[KPI_COLOR], height=300),
                        width="stretch")
    if st.button("Check this prediction in the simulator", disabled=not shifts):
        reg = truth["regimes"][regime_idx]
        sim = simulator.simulate(simulator.SimConfig(), shift=shifts)
        w = slice(reg["t_start"] + 50, reg["t_end"])
        p0, p1 = df["fail_prob"].iloc[w].mean(), sim["fail_prob"].iloc[w].mean()
        st.success(f"Simulator, same random noise, intervention applied: failure probability "
                   f"{100 * p0:.1f}% → {100 * p1:.1f}% ({100 * (p0 - p1) / p0:+.0f}% relative). "
                   f"The twin predicted {100 * r['rel_reduction']:+.0f}%.")
    st.caption("The twin is a linear structural causal model fitted on the discovered graph. "
               "A setpoint change shifts the setpoint's level and keeps its normal fluctuation.")

# ---------------------------------------------------------------- 4 recommendation
with tabs[3]:
    st.subheader("Intervention recommendation engine: the smallest fix")
    target = st.slider("Target: cut failure probability by", 10, 80, 50, 5, format="%d%%")
    rec = cached_fix(regime_idx, target)
    st.success("**Recommendation:** " + twin.sentence(rec, UNITS))
    rows = []
    for r in rec:
        f = r["fix"]
        rows.append({
            "setpoint": r["variable"],
            "smallest change that reaches target": pct_label(r["variable"], f["pct"]) if f else "not reachable within ±30%",
            "failure prob after": f"{100 * f['p_fail_after']:.1f}%" if f else "—",
            "best possible at ±30%": f"{100 * r['rel_reduction_at_max_change']:.0f}% lower",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if target == 50:
        st.markdown("**Checked against the simulator** (recommendation applied to the real "
                    "simulated machine, same noise):")
        chk = pd.DataFrame(rreg["simulator_check"])
        chk["predicted"] = (100 * chk["predicted_rel_reduction"]).round(1).astype(str) + "%"
        chk["simulator"] = (100 * chk["simulated_rel_reduction"]).round(1).astype(str) + "%"
        st.dataframe(chk[["variable", "pct", "predicted", "simulator"]], hide_index=True,
                     width="stretch")

# ---------------------------------------------------------------- 5 confidence
with tabs[4]:
    st.subheader("Confidence & explanation layer")
    conf = pd.DataFrame([e for e in dreg["bootstrap_confidence"] if not e["self_lag"]])
    conf["link"] = conf["source"] + " → " + conf["target"] + " (lag " + conf["lag"].astype(str) + ")"
    tset = {(e["source"], e["target"], e["lag"]) for e in truth["regimes"][regime_idx]["edges"]}
    conf["in ground truth"] = [("yes" if (a, b, c) in tset else "no")
                               for a, b, c in zip(conf.source, conf.target, conf.lag)]
    top = conf.sort_values("confidence", ascending=False).head(18)
    fig = px.bar(top[::-1], x="confidence", y="link", orientation="h", color="in ground truth",
                 color_discrete_map={"yes": POS_COLOR, "no": "#BBBBBB"}, height=520,
                 title=f"How often each link is found across {disc['bootstrap_samples']} bootstrap resamples")
    fig.add_vline(x=0.9, line_dash="dash", annotation_text="trusted ≥ 90%",
                  annotation_position="bottom left")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Why each setpoint matters (or doesn't)**")
    for v in CANDIDATES:
        badge = "🟢" if abs(twin.total_effect(scm, v, KPI)) > 0.05 else "⚪"
        st.markdown(f"{badge} {twin.explain(scm, v, KPI)}")

# ---------------------------------------------------------------- 6 data
with tabs[5]:
    st.subheader("Demo data")
    sim_tab, real_tab = st.tabs(["Simulated machine (ground truth known)", "Real data: AI4I 2020"])
with sim_tab:
    st.markdown(
        f"**{len(df):,} time steps × {len(V)} sensors**, simulated from a known linear lagged "
        f"causal model. Traps built in: confounder `{truth['confounder']}`, decoy "
        f"`{truth['decoy']}`, unrelated `{truth['distractor']}`, and a regime change at "
        f"t = {truth['regime_change_t']}. Failure rate {100 * df['failure'].mean():.1f}%.")
    show = st.multiselect("Sensors", V, default=[KPI, "motor_temp", truth["decoy"]])
    if show:
        long = df[show].iloc[::3].reset_index().melt("t", var_name="sensor", value_name="value")
        f = px.line(long, x="t", y="value", color="sensor", height=360)
        f.add_vline(x=truth["regime_change_t"], line_dash="dash")
        st.plotly_chart(f, width="stretch")
    reg = truth["regimes"][regime_idx]
    st.markdown("**Ground-truth causal links** (hidden from the engine; used only for scoring)")
    st.dataframe(pd.DataFrame([e for e in reg["edges"] if not e["self_lag"]]),
                 hide_index=True, width="stretch")
    st.download_button("Download simulated data (CSV)", df.to_csv().encode(),
                       "causaltwin_simulated.csv", "text/csv")

with real_tab:
    from causaltwin import ai4i as ai4i_mod
    res, fixes, raw = load_ai4i()
    st.markdown(
        "**AI4I 2020 Predictive Maintenance** (UCI Machine Learning Repository, CC BY 4.0): "
        f"{res['counts']['got']['rows']:,} machines, {res['counts']['got']['failure']} failures. "
        "It has no time axis, so it is used as a **rule twin**: its documented generator says "
        "exactly which physical thresholds cause each failure mode, which gives real data with "
        "a known mechanism.")
    st.caption("Integrity check: row and failure-mode counts match the published dataset "
               f"({'✅ match' if res['counts']['ok'] else '❌ mismatch'}).")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Failure thresholds learned from data vs. the published mechanism**")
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
    with c2:
        v = res["verification_on_published_rules"]["no_tool_change"]
        n = res["naive_correlation_policy"]
        st.metric("At-risk machines that really failed",
                  f"{res['at_risk_actual_failures']} / {res['at_risk_machines']}")
        st.metric("Fixed by CausalTwin's smallest change",
                  f"{v['fixed_under_published_rules']} / {res['at_risk_machines']}",
                  help="Checked against the published rules, not the learned ones")
        st.metric("Fixed by 'reduce torque 10%' (correlation)",
                  f"{n['fixed']} / {n['at_risk']}",
                  help="Torque has the highest correlation with failure")
        st.caption(f"Median fix: {res['median_fix_cost_pct']:.0f}% total change. "
                   f"{res['fixes_needing_an_increase']} of the fixes need speed or torque to go "
                   f"**up**, which a correlation-driven rule would never suggest. "
                   f"Low-power machines fixed by the correlation rule: {n['low_power_fixed']} of "
                   f"{n['low_power_machines']}.")
    st.markdown("**Smallest fix for one machine**")
    ok = fixes.dropna(subset=["fix_cost"])
    udi = st.selectbox("Machine (UDI)", ok["UDI"].tolist(),
                       format_func=lambda u: f"{u} · {ok.set_index('UDI').loc[u, 'modes']}")
    row = ok.set_index("UDI").loc[udi].to_dict() | {"UDI": udi}
    st.success(ai4i_mod.sentence(row))
    st.dataframe(ok[ok.UDI == udi], hide_index=True, width="stretch")
