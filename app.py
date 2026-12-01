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
st.set_page_config(page_title="CausalTwin · causal digital twin", page_icon=":material/hub:",
                   layout="wide", initial_sidebar_state="collapsed", menu_items={"About": "CausalTwin: SNH'26 AI track, problem SNH-AI-01."})

CSS = """
<style>
.block-container {padding-top: 3rem; padding-bottom: 3rem; max-width: 1440px;}
.ct-eyebrow {font-size: 0.78rem; font-weight: 600; letter-spacing: 0.14em; color: #C2540A;
             margin: 0 0 0.2rem 0;}
.ct-legend {font-size: 0.85rem; color: #4A5568;}
.ct-legend span.dot {font-size: 1.1rem; vertical-align: -1px;}
.ct-lead {font-size: 1.2rem; color: #4A5568; max-width: 60rem; margin-top: -0.4rem;}
div[data-testid="stMetric"] {background: #FFFFFF;}
div[data-testid="stMetricLabel"] p {color: #4A5568;}
.ct-new {color: #C2540A; font-weight: 600;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def load():
    df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
    truth = json.loads((ROOT / "data" / "truth.json").read_text())
    disc = json.loads((ROOT / "results" / "discovery.json").read_text())
    dyn = json.loads((ROOT / "results" / "dynamic.json").read_text())
    rec = json.loads((ROOT / "results" / "recommendations.json").read_text())
    return df, truth, disc, dyn, rec


@st.cache_data
def headline():
    """Numbers for the summary strip, read from results/ (nothing hard-coded)."""
    _, truth_, disc_, _, rec_ = load()
    a4 = json.loads((ROOT / "results" / "ai4i.json").read_text())
    regs = disc_["regimes"]
    decoy = truth_["decoy"]
    err = max(abs(c["predicted_rel_reduction"] - c["simulated_rel_reduction"])
              for r in rec_["regimes"] for c in r["simulator_check"])
    return {
        "n_regimes": len(regs),
        "decoy_rejected": sum(decoy not in r["kpi_parents"]["pcmci"] for r in regs),
        "decoy_corr": sum(decoy in r["kpi_parents"]["lagged_corr"] for r in regs),
        "decoy_granger": sum(decoy in r["kpi_parents"]["granger"] for r in regs),
        "precision": min(r["stable_graph_score"]["precision"] for r in regs),
        "recall": min(r["stable_graph_score"]["recall"] for r in regs),
        "max_err_pts": 100 * err,
        "ai4i_fixed": a4["verification_on_published_rules"]["no_tool_change"]["fixed_under_published_rules"],
        "ai4i_at_risk": a4["at_risk_machines"],
        "ai4i_naive": a4["naive_correlation_policy"]["fixed"],
        "h2h": load_h2h()["regime 1 (method built here)"],
    }


@st.cache_data
def load_h2h():
    """Summary of scripts/head_to_head.py (200 simulated machines per condition)."""
    return json.loads((ROOT / "results" / "head_to_head.json").read_text())["summary"]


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
REGIME_LABELS = ["Regime 1 · healthy (t < 2000)", "Regime 2 · degraded coolant (t ≥ 2000)"]


def pretty(v):
    return v.replace("_", " ")


@st.cache_data(max_entries=64)
def cached_graph(edges, title, highlight=None):
    """Building the arrow annotations is the slowest part of a rerun, so cache per input."""
    return graph_figure(edges, truth, title, highlight=set(highlight) if highlight else None)


@st.cache_data
def cached_interval(regime_idx: int, var: str, pct: float):
    """90% range of a prediction: refit the twin on 100 block-bootstrap resamples."""
    _, truth_, disc_, _, _ = load()
    _, _, seg_ = fitted_twin(regime_idx)
    edges = [(e["source"], e["target"], e["lag"]) for e in disc_["regimes"][regime_idx]["bootstrap_confidence"]
             if e["confidence"] >= 0.9]
    return twin.effect_interval(seg_[truth_["variables"] + ["failure"]], edges, truth_["kpi"],
                                {var: twin.to_model_delta(var, pct, truth_["units"])}, B=100)


@st.cache_resource
def replay(regime_idx: int):
    from causaltwin import counterfactual as cf
    scm_, _, seg_ = fitted_twin(regime_idx)
    return cf.Replay(scm_, seg_.reset_index(drop=True))


@st.cache_data
def explain_one(regime_idx: int, pos: int):
    """Counterfactual explanation of the failure at row `pos` of the regime, plus the
    simulator's verdict for each suggested change (same noise)."""
    from causaltwin import counterfactual as cf
    _, truth_, _, _, _ = load()
    _, fm_, seg_ = fitted_twin(regime_idx)
    rp = replay(regime_idx)
    t0 = truth_["regimes"][regime_idx]["t_start"]
    ex = cf.explain_failure(rp, fm_, truth_["kpi"], pos, CANDIDATES, truth_["units"], 20, 10.0,
                            t_offset=t0)
    for a in ex["actions"]:
        d = twin.to_model_delta(a["variable"], a["pct"], truth_["units"])
        sim = simulator.simulate(simulator.SimConfig(), shift={a["variable"]: d},
                                 shift_from=t0 + pos - 20)
        a["actually_avoided"] = bool(sim["failure"].iloc[t0 + pos] == 0)
    best = ex["actions"][0]
    lo, hi = max(rp.L, pos - 40), min(len(seg_) - 1, pos + 5)
    xs = rp.run(pos - 20, hi, shift={best["variable"]: twin.to_model_delta(best["variable"], best["pct"], truth_["units"])})
    ex["window"] = {"t": [t0 + i for i in range(lo, hi + 1)],
                    "observed": rp.X[lo:hi + 1, rp.idx[truth_["kpi"]]].tolist(),
                    "counterfactual": xs[lo:hi + 1, rp.idx[truth_["kpi"]]].tolist()}
    ex["sentence"] = cf.sentence(ex, truth_["kpi"])
    ex["t_abs"] = t0 + pos
    return ex


@st.cache_data
def load_counterfactual():
    return json.loads((ROOT / "results" / "counterfactual.json").read_text())


@st.cache_data
def load_experiment():
    return json.loads((ROOT / "results" / "experiment.json").read_text())


@st.cache_data
def load_json(name: str):
    return json.loads((ROOT / "results" / name).read_text())


@st.cache_data
def load_tep():
    return json.loads((ROOT / "results" / "tep.json").read_text())


@st.cache_data
def csv_bytes():
    return load()[0].to_csv().encode()


def legend():
    dots = " &nbsp; ".join(f"<span class='dot' style='color:{c}'>●</span> {role}"
                           for role, c in ROLE_COLOR.items())
    st.markdown(f"<p class='ct-legend'>{dots} &nbsp;|&nbsp; "
                f"<span style='color:{POS_COLOR}'>➜</span> increases &nbsp; "
                f"<span style='color:{NEG_COLOR}'>➜</span> decreases &nbsp;|&nbsp; "
                f"thicker arrow = more confident</p>", unsafe_allow_html=True)


def pct_label(v, pct):
    u = UNITS[v]
    phys = u["nominal"] * (1 + pct / 100)
    sep = "" if u["unit"] == "%" else " "
    return f"{pct:+.1f}% ({u['nominal']:g} → {phys:.4g}{sep}{u['unit']})"


# ---------------------------------------------------------------- header
H = headline()
st.markdown('<p class="ct-eyebrow">SNH’26 · AI TRACK · SNH-AI-01</p>', unsafe_allow_html=True)
st.title("CausalTwin")
st.markdown('<p class="ct-lead">A failure predictor tells you a machine will fail. CausalTwin '
            'tells you which change actually prevents it, how sure it is, and which experiment '
            'to run when the data cannot decide. It learns a cause-and-effect graph from sensor '
            'time series, simulates interventions and recommends the smallest fix.</p>',
            unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
hh = H["h2h"]
k1.metric("Best lever picked, 200 fresh machines",
          f"{hh['causaltwin']['matched_oracle']} / {hh['episodes']}", border=True,
          help=f"Each method picks one 10% change; the simulator judges it. SHAP on an XGBoost "
               f"failure model: {hh['shap']['matched_oracle']} / {hh['episodes']}, correlation: "
               f"{hh['correlation']['matched_oracle']} / {hh['episodes']}. Simulated, regime 1; "
               f"held-out regime and hidden-confounder results in tab 1.")
k2.metric("Real cut in failures: CausalTwin vs. SHAP",
          f"{hh['causaltwin']['mean_real_cut_pct']:.0f}% vs. {hh['shap']['mean_real_cut_pct']:.0f}%",
          border=True,
          help=f"Average relative cut in failure probability when the advice is applied in the "
               f"simulator. Following SHAP made failures more likely on "
               f"{hh['shap']['worse_than_doing_nothing']} / {hh['episodes']} machines; "
               f"CausalTwin on {hh['causaltwin']['worse_than_doing_nothing']}.")
SFh = load_json("stale_fix.json")["summary"]
k3.metric("Plant change caught (alarm)",
          f"{SFh['twin_alarm']['detected_after_change']} / {SFh['changing_machines']}", border=True,
          help=f"Median {SFh['twin_alarm']['delay_steps_median']:.0f} steps after the change; the "
               f"changed mechanism was named on {SFh['equation_blamed'].get('motor_temp', 0)}. A "
               f"monitor on the KPI alone caught {SFh['kpi_alarm']['detected_after_change']}. "
               f"False alarms: {SFh['twin_alarm']['false_alarm_unchanged_machines']} / "
               f"{SFh['unchanged_machines']} machines that never change. Tab 2.")
k4.metric("Real data (AI4I): machines fixed", f"{H['ai4i_fixed']} / {H['ai4i_at_risk']}",
          border=True,
          help=f"AI4I 2020, checked on the published failure rules. The correlation rule "
               f"'reduce torque 10%' fixes {H['ai4i_naive']}.")

c_reg, c_note = st.columns([5, 6], vertical_alignment="center", gap="large")
with c_reg:
    regime_idx = st.radio("Operating regime", [0, 1], format_func=lambda i: REGIME_LABELS[i],
                          horizontal=True, key="regime")
with c_note:
    st.caption(":material/science: Tabs 1–5 use a **simulated** machine whose true causal graph "
               "is known, so every claim can be checked. At t = 2000 the coolant loses half its "
               "effect and spindle speed starts heating the motor. Tab 6 adds **real** data (AI4I "
               "2020) and the Tennessee Eastman industrial benchmark (52 variables). "
               "Evidence: head-to-head vs. SHAP in tab 1, plant-change alarm in tab 2, which "
               "test to run next in tab 5.")

with st.sidebar:
    st.markdown("### CausalTwin")
    st.caption("A causal digital twin for predictive maintenance. Built from scratch for SNH’26, "
               "1–6 Dec 2026.")
    st.divider()
    st.markdown("**Method**")
    st.caption("PCMCI with partial-correlation tests (tigramite), max lag 3, α = 0.01; 100 "
               "block-bootstrap resamples; linear structural causal model; smallest-fix search "
               "over ±30%. Everything runs on a CPU, no LLM.")
    st.markdown("[Source code](https://github.com/Benzene071106/causaltwin)")

scm, fm, seg = fitted_twin(regime_idx)
dreg = disc["regimes"][regime_idx]
rreg = recj["regimes"][regime_idx]

tabs = st.tabs([":material/flag: Start here · Operator view", "1 · Causal AI engine · head-to-head",
                "2 · Dynamic graph · change alarm", "3 · What-if simulator", "4 · Recommendation engine",
                "5 · Confidence · next experiment", "6 · Demo data"])

# ---------------------------------------------------------------- 0 operator view
with tabs[0]:
    rec0 = cached_fix(regime_idx, 50)
    best0 = next((r for r in rec0 if r["fix"]), None)
    p_base = float(fm.prob(seg[KPI].to_numpy()).mean())
    o1, o2 = st.columns([1, 2], gap="large")
    with o1:
        st.markdown("##### Machine status")
        st.metric("Failure risk per step, this regime", f"{100 * p_base:.0f}%", border=True,
                  help="Average P(failure) from the twin's failure model over the regime.")
        st.markdown("A failure here is a bearing-stress event the twin is trained to predict. "
                    "Target: cut the risk in half with the smallest change.")
        if regime_idx == 1:
            st.warning("**Behaviour changed at t ≈ 2000.** The coolant lost half its effect and "
                       "spindle speed started heating the motor. The best lever switched from "
                       "load to spindle speed.", icon=":material/published_with_changes:")
    with o2:
        st.markdown("##### Do this")
        if best0:
            f0 = best0["fix"]
            iv0 = cached_interval(regime_idx, best0["variable"], f0["pct"])
            verb0 = "Reduce" if f0["pct"] < 0 else "Increase"
            st.success(f"### {verb0} {pretty(best0['variable'])} by {abs(f0['pct']):.1f}%\n"
                       f"{pct_label(best0['variable'], f0['pct'])}. Expected: failure risk "
                       f"{100 * f0['p_fail_before']:.1f}% → {100 * f0['p_fail_after']:.1f}% "
                       f"(a {100 * f0['rel_reduction']:.0f}% cut; 90% range "
                       f"{100 * iv0['low']:.0f}–{100 * iv0['high']:.0f}%).")
            st.markdown("**Why:** " + twin.explain(scm, best0["variable"], KPI))
            chk0 = next((c for c in rreg["simulator_check"] if c["variable"] == best0["variable"]), None)
            if chk0:
                st.caption(f":material/verified: Checked on the simulated plant: a "
                           f"{100 * chk0['simulated_rel_reduction']:.0f}% cut.")
        st.markdown("##### Don't do this")
        st.error(f"**Don't touch {pretty(truth['decoy'])}.** It rises with failures, so correlation "
                 f"and Granger tools flag it, but it has no causal path to {pretty(KPI)}. "
                 f"Changing it by 30% changes failure risk by 0%.", icon=":material/block:")
    st.divider()
    st.markdown("##### Is it worth it? Your numbers")
    st.caption("Enter your own costs. The defaults are placeholders to show the calculation, not "
               "real figures.")
    q1, q2, q3 = st.columns(3)
    cost_fail = q1.number_input("Cost of one failure event", min_value=0.0, value=5_000.0, step=1_000.0,
                                help="Repair, scrap and downtime, in your currency")
    cost_pct = q2.number_input("Cost of a 1% setpoint change, per 1,000 steps", min_value=0.0,
                               value=20_000.0, step=1_000.0, help="For example lost throughput")
    horizon = q3.number_input("Planning horizon (steps)", min_value=100, value=1_000, step=100)
    rows_c = []
    for r in rec0:
        f = r["fix"]
        pct = f["pct"] if f else (-1 if r["total_effect_on_kpi"] > 0 else 1) * r["max_pct"]
        wi = twin.what_if(scm, fm, seg[KPI], KPI, {r["variable"]: twin.to_model_delta(r["variable"], pct, UNITS)})
        avoided = horizon * wi["abs_reduction"]
        cost = abs(pct) * cost_pct * horizon / 1000
        rows_c.append({"action": f"{pretty(r['variable'])} {pct:+.1f}%",
                       "failures avoided": round(avoided, 1),
                       "value of avoided failures": round(avoided * cost_fail),
                       "cost of the change": round(cost),
                       "net": round(avoided * cost_fail - cost)})
    cdf = pd.DataFrame(rows_c).sort_values("net", ascending=False)
    st.dataframe(cdf, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%,d") for c in
                                ["value of avoided failures", "cost of the change", "net"]})
    st.caption(f"Failures avoided = horizon × (risk before − risk after), from the twin. The decoy "
               f"row shows what acting on correlation costs: you pay for the change and avoid nothing.")

# ---------------------------------------------------------------- 1 engine
with tabs[1]:
    st.subheader("Causal AI engine: causes, not correlations")
    kp = dreg["kpi_parents"]
    rows = []
    for v in [x for x in V if x != KPI]:
        name = f"{pretty(v)} (decoy)" if v == truth["decoy"] else pretty(v)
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
        st.markdown(f"**Direct causes of {pretty(KPI)}: three methods vs. the ground truth**")
        st.dataframe(pd.DataFrame(rows).style.apply(_mark, subset=["correlation", "Granger", "CausalTwin"]),
                     hide_index=True, width="stretch")
        st.caption("Shaded cells disagree with the ground truth.")
        st.markdown(
            f"Correlation and Granger both flag **{pretty(truth['decoy'])}**, a fan that only "
            f"spins up when the shop floor is hot. Changing it would do nothing. CausalTwin "
            f"conditions on {pretty(truth['confounder'])} and rejects it.")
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
    st.markdown("#### Head-to-head: does following each method's advice reduce failures?")
    st.caption("200 fresh simulated machines per condition (seeds never used before). Each method "
               "picks one lever and a direction; the change is fixed at 10% and applied in the "
               "simulator, which measures the real cut in failure probability. SHAP = TreeSHAP on "
               "an XGBoost failure classifier, the usual explainable-maintenance recipe.")
    H2 = load_h2h()
    meth = [("correlation", "Correlation"), ("granger", "Granger"), ("shap", "SHAP"),
            ("causaltwin", "CausalTwin"), ("random", "Random"), ("oracle", "Oracle (best)")]
    h_rows = []
    for cond, r in H2.items():
        row = {"condition": cond}
        for k, lab in meth:
            m = r[k]
            row[lab] = (f"{m['mean_real_cut_pct']:.0f}%" if k in ("random", "oracle") else
                        f"{m['mean_real_cut_pct']:.0f}% · best {m['matched_oracle']}/{r['episodes']}")
        h_rows.append(row)
    st.dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch")
    r_hid = H2["regime 1, confounder hidden"]
    st.caption(f"Average real cut · machines where the best possible lever was picked. Honest "
               f"limits: this simulator is linear, which is what the twin assumes. In the "
               f"held-out regime Granger ties CausalTwin on every machine. With the confounder "
               f"hidden, CausalTwin still picks a helpful lever but its predicted cut is off by "
               f"{r_hid['causaltwin_prediction_abs_error_pts_mean']:.0f} points on average "
               f"(1 point when it is measured), which is why the next-best experiment exists "
               f"(tab 5).")
    edges = [{"source": e["source"], "target": e["target"], "lag": e["lag"],
              "weight": scm.coefs.get((e["source"], e["target"], e["lag"]), 0.0),
              "confidence": e["confidence"]}
             for e in dreg["bootstrap_confidence"] if e["confidence"] >= 0.9 and not e["self_lag"]]
    st.plotly_chart(cached_graph(edges, "Discovered causal graph (bootstrap-stable links)"),
                    width="stretch")
    legend()

# ---------------------------------------------------------------- 2 dynamic
with tabs[2]:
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
        st.plotly_chart(cached_graph(sorted(ed, key=lambda e: (e["source"], e["target"], e["lag"])),
                                     f"Window {labels[i]} ({pretty(w['regime'])})",
                                     highlight=tuple(sorted(new))), width="stretch")
        legend()
    with c2:
        if "score_persistent" in w:
            sp = w["score_persistent"]
            st.metric("Precision / recall vs. truth", f"{sp['precision']:.2f} / {sp['recall']:.2f}")
        else:
            st.metric("Precision / recall vs. truth", "window spans the change")
        has_new = ("spindle_speed", "motor_temp", 1) in pers
        st.markdown((":orange[:material/fiber_new:] **New link detected:** spindle speed → "
                     "motor temp." if has_new else
                     "No spindle speed → motor temp link in this window."))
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
                         "link": f"{pretty(k[0])} → {pretty(k[1])}", "strength": m.get(k, 0.0)})
    fig = px.line(pd.DataFrame(rows), x="t (window centre)", y="strength", color="link",
                  markers=True, title="Link strength over time (partial correlation, 0 = absent)",
                  color_discrete_sequence=["#D55E00", "#E69F00", "#999999", "#0072B2", "#009E73"])
    fig.add_vline(x=dyn["regime_change_t"], line_dash="dash", annotation_text="regime change")
    st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("#### Plant-change alarm: is yesterday's fix still good?")
    SF = load_json("stale_fix.json")["summary"]
    ta, ka = SF["twin_alarm"], SF["kpi_alarm"]
    st.markdown(
        "Every equation of the twin predicts its variable one step ahead. When a mechanism "
        "changes, only the equations that changed start to miss, so the alarm also says "
        "*where* the plant changed. After an alarm the twin re-learns from the next 800 steps "
        f"and re-checks every fix it had offered. {SF['changing_machines']} fresh simulated "
        "machines change at t = 2000; the threshold was set on 50 other machines that never change.")
    a1, a2, a3 = st.columns(3)
    a1.metric("Change caught", f"{ta['detected_after_change']} / {SF['changing_machines']}",
              border=True,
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
        "fix offered before the change": f"{pretty(v)} {b['pct_change_mean']:+.1f}% (avg)",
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

# ---------------------------------------------------------------- 3 what-if
with tabs[3]:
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
              delta=f"{-100 * r['rel_reduction']:+.0f}% relative" if shifts else None,
              delta_color="inverse")
    k = UNITS[KPI]
    m3.metric(f"{pretty(KPI)} shift", f"{r['kpi_shift'] * k['scale']:+.2f} {k['unit']}")
    contrib = pd.DataFrame([{"setpoint": pretty(v),
                             "effect on failure risk (pts)": 100 * twin.what_if(
                                 scm, fm, seg[KPI], KPI, {v: d})["abs_reduction"] * -1}
                            for v, d in shifts.items()])
    if not contrib.empty:
        st.markdown("**Change in failure probability from each setpoint** (percentage points)")
        bar = px.bar(contrib, y="setpoint", x="effect on failure risk (pts)", orientation="h",
                     height=120 + 56 * len(contrib))
        bar.update_traces(marker_color=[NEG_COLOR if x > 0 else POS_COLOR
                                        for x in contrib["effect on failure risk (pts)"]])
        bar.update_layout(bargap=0.35, yaxis_title=None, margin=dict(t=10, b=10))
        st.plotly_chart(bar, width="stretch")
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
with tabs[4]:
    st.subheader("Intervention recommendation engine: the smallest fix")
    target = st.slider("Target: cut failure probability by", 10, 80, 50, 5, format="%d%%")
    rec = cached_fix(regime_idx, target)
    st.success("**Recommendation:** " + twin.sentence(rec, UNITS))
    best = next((r for r in rec if r["fix"]), None)
    if best:
        iv = cached_interval(regime_idx, best["variable"], best["fix"]["pct"])
        st.caption(f":material/insights: Uncertainty: the cut in failure probability is "
                   f"{100 * iv['low']:.0f}–{100 * iv['high']:.0f}% in 90% of {iv['B']} refits of "
                   f"the twin on resampled data (block bootstrap).")
    rows = []
    for r in rec:
        f = r["fix"]
        rows.append({
            "setpoint": pretty(r["variable"]),
            "smallest change that reaches target": pct_label(r["variable"], f["pct"]) if f else "not reachable within ±30%",
            "failure prob after": f"{100 * f['p_fail_after']:.1f}%" if f else "—",
            "best possible at ±30%": f"{100 * r['rel_reduction_at_max_change']:.0f}% lower",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if target == 50:
        st.markdown("**Checked against the simulator** (recommendation applied to the real "
                    "simulated machine, same noise):")
        chk = pd.DataFrame(rreg["simulator_check"])
        chk["predicted"] = [f"{100 * p:.1f}%  ({100 * lo:.0f}–{100 * hi:.0f}%)"
                            for p, (lo, hi) in zip(chk["predicted_rel_reduction"], chk["interval_90"])]
        chk["simulator"] = (100 * chk["simulated_rel_reduction"]).round(1).astype(str) + "%"
        chk["setpoint"] = chk["variable"].map(pretty)
        chk["change"] = chk["pct"].map(lambda x: f"{x:+.1f}%")
        chk["inside 90% range"] = chk["simulated_inside_interval"].map({True: "yes", False: "no"})
        st.dataframe(chk[["setpoint", "change", "predicted", "simulator", "inside 90% range"]],
                     hide_index=True,
                     width="stretch")

# ---------------------------------------------------------------- 5 confidence
with tabs[5]:
    st.subheader("Confidence & explanation layer")
    st.markdown("#### Explain one failure: why did it happen, and what would have prevented it?")
    t0 = truth["regimes"][regime_idx]["t_start"]
    fails = [i for i, f in enumerate(seg["failure"].to_numpy()) if f == 1 and i >= 40]
    pos = st.selectbox("Failure event", fails[::-1], format_func=lambda i: f"t = {t0 + i}",
                       help="Most recent first", key=f"cf_{regime_idx}")
    ex = explain_one(regime_idx, pos)
    st.info(ex["sentence"], icon=":material/history:")
    cA, cB = st.columns([3, 2])
    with cA:
        b = ex["actions"][0]
        wdf = pd.DataFrame({"t": ex["window"]["t"] * 2,
                            "bearing stress": ex["window"]["observed"] + ex["window"]["counterfactual"],
                            "history": ["what happened"] * len(ex["window"]["t"]) +
                                       [f"had {pretty(b['variable'])} been {abs(b['pct']):.0f}% "
                                        f"{'lower' if b['pct'] < 0 else 'higher'}"] * len(ex["window"]["t"])})
        figc = px.line(wdf, x="t", y="bearing stress", color="history", height=300,
                       color_discrete_sequence=[NEG_COLOR, POS_COLOR])
        figc.add_vline(x=ex["t_abs"], line_dash="dash", annotation_text="failure")
        figc.add_vline(x=ex["t_abs"] - 20, line_dash="dot", annotation_text="change made")
        figc.update_layout(legend_title=None, legend=dict(orientation="h", y=-0.3), margin=dict(t=20))
        st.plotly_chart(figc, width="stretch")
    with cB:
        st.dataframe(pd.DataFrame([{"change 20 steps earlier": f"{pretty(a['variable'])} {a['pct']:+.0f}%",
                                    "twin: chance avoided": f"{100 * a['p_avoided']:.0f}%",
                                    "simulator: avoided?": "yes" if a["actually_avoided"] else "no"}
                                   for a in ex["actions"]]), hide_index=True, width="stretch")
        CF = load_counterfactual()
        sl = CF["summary"]["load"]
        st.caption(f"Each answer is a probability, so single cases can go either way. Checked on all "
                   f"{sl['failures']} failures of regime 1 with the same noise: for 'load −10%' the twin "
                   f"predicted {100 * sl['mean_predicted_p_avoided']:.0f}% avoided on average and "
                   f"{100 * sl['actually_avoided_rate']:.0f}% were; when it said 80–100%, "
                   f"{100 * CF['calibration_load'][-1]['actual']:.0f}% were. Method: abduction, "
                   "action, prediction on the fitted twin (Pearl).")
    st.divider()
    conf = pd.DataFrame([e for e in dreg["bootstrap_confidence"] if not e["self_lag"]])
    conf["link"] = (conf["source"].map(pretty) + " → " + conf["target"].map(pretty)
                    + " (lag " + conf["lag"].astype(str) + ")")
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
        badge = (":green[:material/check_circle:]" if abs(twin.total_effect(scm, v, KPI)) > 0.05
                 else ":gray[:material/block:]")
        st.markdown(f"{badge} {twin.explain(scm, v, KPI)}")

    st.divider()
    st.markdown("#### When the data cannot decide: the next-best experiment")
    X = load_experiment()
    st.markdown(
        f"Observational data has a blind spot: a cause nobody measures. Here we **hide "
        f"{pretty(X['hidden_variable'])}** from the engine. The fan then looks like a cause of "
        f"{pretty(KPI)} (link found: fan current → motor temp), and the twin is wrong. Instead of "
        "trusting it, CausalTwin designs the smallest safe test for each lever: switch the change "
        "on and off in alternating blocks, sized from the noise in past data to have 90% power. "
        "The test is run on the simulated plant with fresh noise.")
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
            rows.append({"lever": pretty(pl["variable"]), "test": f"needs more than {pl['max_steps']} steps",
                         "twin predicted": "—", "measured (95% interval)": "—", "verdict": "not tested",
                         "same verdict in 50 reruns": "—"})
            continue
        c = pl["chosen"]
        rep_ = X["repeatability_50_seeds"].get(pl["variable"], {})
        rows.append({"lever": pretty(pl["variable"]),
                     "test": f"{c['pct']:+.0f}%, {c['cycles']} on/off cycles ({c['steps']} steps)",
                     "twin predicted": f"{r['predicted']:+.2f}",
                     "measured (95% interval)": f"{r['estimate']:+.2f} ({r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f})",
                     "verdict": r["verdict"],
                     "same verdict in 50 reruns": f"{rep_.get(r['verdict'], 0)} / 50"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Change in {pretty(KPI)} (index units). Each test is sized to detect an effect two "
               "thirds as large as the twin predicts, because a twin with a hidden confounder can "
               "overestimate. The tests also correct the size: load works, but less than the twin "
               f"thought, so the recommendation moves from {X['before']['pct']:+.1f}% to "
               f"{X['after']['pct']:+.1f}% {pretty(X['after']['variable'])}.")
    SX = load_json("stress_experiment.json")["summary"]
    dv, rv = SX["decoy_verdicts"], SX["real_lever_verdicts"]
    st.warning(
        f"**Stress test on {SX['machines']} fresh machines: this example is a favourable case.** "
        f"The decoy test said *no effect* on {dv['no effect']} machines, *inconclusive* on "
        f"{dv['inconclusive']}, and never confirmed the decoy ({dv['confirmed']} / {SX['machines']}). "
        f"Real-lever tests were right {rv['confirmed']} times and wrong "
        f"{rv['no effect'] + rv['opposite']} times. But the average real cut only improved from "
        f"{100 * SX['mean_real_cut_before']:.0f}% to {100 * SX['mean_real_cut_after']:.0f}%: the "
        "tests are sized to *detect* an effect, not to *measure* its size precisely. Use the "
        "experiment to rule out a false lever, not as a guaranteed better fix.",
        icon=":material/science:")

    st.markdown("#### Which test next? Spend plant time where it changes the decision")
    XC = load_json("experiment_curve.json")["summary"]
    st.markdown(
        "Tests cost plant time, so the order matters. CausalTwin tests the lever its current "
        "fix is built on, because that lever's effect size decides whether the fix hits the "
        "target, and moves to the runner-up once it is precise. After each round of "
        f"{XC['steps_per_round']} steps it updates its belief and re-plans. Same budget, "
        f"{XC['machines']} fresh simulated machines with the confounder hidden:")
    gaps = XC["mean_gap_to_target_pts_by_round"]
    long = pd.DataFrame([{"plant steps spent on tests": r * XC["steps_per_round"], "policy": p,
                          "gap to 50% target (pts)": g}
                         for p, gs in gaps.items() for r, g in enumerate(gs)])
    fg = px.line(long, x="plant steps spent on tests", y="gap to 50% target (pts)",
                 color="policy", markers=True, height=380,
                 color_discrete_map={"decision-focused": POS_COLOR, "round-robin": "#7A869A",
                                     "random": "#BBBBBB", "no experiments": NEG_COLOR})
    st.plotly_chart(fg, width="stretch")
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
        f"the decoy never carries the fix. Ruling the decoy out is the job of the screening tests "
        f"above.")

# ---------------------------------------------------------------- 6 data
with tabs[6]:
    st.subheader("Demo data")
    sim_tab, real_tab, tep_tab = st.tabs(["Simulated machine (ground truth known)",
                                          "Real data: AI4I 2020",
                                          "Industrial benchmark: Tennessee Eastman"])
with sim_tab:
    st.markdown(
        f"**{len(df):,} time steps × {len(V)} sensors**, simulated from a known linear lagged "
        f"causal model. Traps built in: confounder {pretty(truth['confounder'])}, decoy "
        f"{pretty(truth['decoy'])}, unrelated {pretty(truth['distractor'])}, and a regime change at "
        f"t = {truth['regime_change_t']}. Failure rate {100 * df['failure'].mean():.1f}%.")
    show = st.multiselect("Sensors", V, default=[KPI, "motor_temp", truth["decoy"]],
                          format_func=pretty)
    if show:
        long = df[show].iloc[::3].reset_index().melt("t", var_name="sensor", value_name="value")
        f = px.line(long, x="t", y="value", color="sensor", height=360)
        f.add_vline(x=truth["regime_change_t"], line_dash="dash")
        st.plotly_chart(f, width="stretch")
    reg = truth["regimes"][regime_idx]
    st.markdown("**Ground-truth causal links** (hidden from the engine; used only for scoring)")
    st.dataframe(pd.DataFrame([e for e in reg["edges"] if not e["self_lag"]]),
                 hide_index=True, width="stretch")
    st.download_button("Download simulated data (CSV)", csv_bytes(),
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
               f"({':green[match]' if res['counts']['ok'] else ':red[mismatch]'}).")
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
    modes = dict(zip(ok["UDI"], ok["modes"]))
    udi = st.selectbox("Machine (UDI)", ok["UDI"].tolist(), format_func=lambda u: f"{u} · {modes[u]}")
    row = ok.set_index("UDI").loc[udi].to_dict() | {"UDI": udi}
    st.success(ai4i_mod.sentence(row))
    st.dataframe(ok[ok.UDI == udi], hide_index=True, width="stretch")


with tep_tab:
    T = load_tep()
    LBL = T["labels"]
    test = T["splits"]["test"]
    st.markdown(
        f"**Tennessee Eastman Process**: the standard benchmark for fault diagnosis in process "
        f"plants, a simulator of a real Eastman Chemical plant (Downs & Vogel 1993; closed-loop data "
        f"by Russell, Chiang & Braatz 2000). **{T['variables']} sensors and valves**, one sample "
        f"every 3 minutes. It is not our simulator, and it is not real plant data.")
    st.markdown(
        "**Task:** a fault starts. Which of the 52 variables is the root cause? CausalTwin learns "
        f"the causal graph from {T['normal_samples']} samples of normal operation "
        f"({T['discovery_runtime_s']:.0f} s, PCMCI+ with same-sample links), fits one equation per "
        "variable, and ranks variables by how badly *their own* equation breaks. Symptoms "
        "downstream still follow their equations, because their causes explain them.")
    names = {"loudest": "Loudest symptom (largest deviation)", "first_alarm": "First alarm",
             "causal": "CausalTwin (largest mechanism break)"}
    c1, c2 = st.columns([2, 3])
    with c1:
        summ = pd.DataFrame([{"method": names[m], "root cause ranked #1": f"{v['top1']} / {test['faults']}",
                              "in top 3": f"{v['top3']} / {test['faults']}"}
                             for m, v in test["summary"].items()])
        st.dataframe(summ, hide_index=True, width="stretch")
        st.caption(f"Test files, first {T['window_minutes']} min after the fault. The ground truth "
                   "(the variables at the equipment where each disturbance enters) was committed to "
                   "git before any run. The method was chosen on the separate training files. "
                   "Result: CausalTwin beats the loudest-symptom rule and ties the first-alarm rule.")
        W = load_json("tep_window_sensitivity.json")["windows"]
        st.caption("Window sensitivity (test files, top 1 of 12): " + "; ".join(
            f"{int(w) * 3 // 60} h: CausalTwin {v['test']['causal']['top1']}, first alarm "
            f"{v['test']['first_alarm']['top1']}, loudest {v['test']['loudest']['top1']}"
            for w, v in W.items()) + ". First alarm is steadier; CausalTwin matches it only at 3 h.")
    with c2:
        sc = T["showcase"]
        st.markdown("**Fault 7, C header pressure loss: the loudest symptom is not the cause**")
        for kind, label in (("raw_z", "Raw deviation from normal (σ): what an alarm panel sees"),
                            ("residual_z", "Mechanism break (σ): deviation from what its causes predict")):
            rows = [{"sample": t_, "σ": abs(y) if y is not None else None, "variable": LBL[v]}
                    for v, ys in sc[kind].items() for t_, y in zip(sc["t"], ys)]
            figt = px.line(pd.DataFrame(rows), x="sample", y="σ", color="variable", height=250,
                           title=label)
            figt.add_vline(x=160, line_dash="dash", annotation_text="fault starts")
            figt.update_layout(margin=dict(t=40, b=10), legend_title=None,
                               legend=dict(orientation="h", y=-0.35))
            st.plotly_chart(figt, width="stretch")
        st.caption("Top: reactor and separator pressure deviate most. Bottom: once each variable is "
                   "compared with what its causes predict, the stream 4 feed valve shows the largest and most persistent break. That "
                   "valve is where the fault enters.")
    per = pd.DataFrame([{"fault": f"IDV {r['idv']}: {r['fault']}",
                         "CausalTwin rank": r["rank_causal"], "first alarm rank": r["rank_first_alarm"],
                         "loudest rank": r["rank_loudest"],
                         "CausalTwin top 3": ", ".join(LBL[v] for v in r["causal_top3"])}
                        for r in test["per_fault"]])
    st.markdown("**Every fault tested** (rank of the true root cause among 52 variables; 1 is best)")
    st.dataframe(per, hide_index=True, width="stretch")
    st.caption("Misses are shown, not hidden. Faults 15 and 21 (a sticking or frozen valve) barely "
               "move the process in the first 3 hours: no method ranks the true cause in its top 10.")

st.divider()
st.caption("CausalTwin · SNH’26 AI track · Data: our own simulator (labelled as simulated "
           "everywhere), the AI4I 2020 Predictive Maintenance Dataset (UCI, CC BY 4.0) and the "
           "Tennessee Eastman Process benchmark (Braatz group data). "
           "Every number on this page is read from results/, which the scripts in the repository "
           "regenerate.")
