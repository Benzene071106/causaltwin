"""Dashboard: the state of the machine, the current advice and the evidence behind it.
Every number is read from results/ or computed live by the fitted twin."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ctui import components as C
from ctui import data as D
from ctui import theme

df, truth, disc, dyn, recj = D.load()
KPI = truth["kpi"]
R = D.regime()
H = D.headline()
hh = H["h2h"]

C.page_header(
    "Overview", "Dashboard",
    "A failure predictor tells you a machine will fail. CausalTwin tells you **which change "
    "actually prevents it**, how sure it is, and which experiment to run when the data cannot "
    "decide. It learns a cause-and-effect graph from sensor time series, simulates interventions "
    "and recommends the smallest fix.",
    badges=[(D.REGIME_SHORT[R], "accent"), ("Simulated machine · ground truth known", "")])

# ---------------------------------------------------------------- evidence KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Best lever picked, 200 fresh machines",
          f"{hh['causaltwin']['matched_oracle']} / {hh['episodes']}", border=True,
          help=f"Each method picks one 10% change; the simulator judges it. SHAP on an XGBoost "
               f"failure model: {hh['shap']['matched_oracle']} / {hh['episodes']}, correlation: "
               f"{hh['correlation']['matched_oracle']} / {hh['episodes']}. Simulated, regime 1; "
               f"held-out regime and hidden-confounder results on the Causal discovery page.")
k2.metric("Real cut in failures: CausalTwin vs. SHAP",
          f"{hh['causaltwin']['mean_real_cut_pct']:.0f}% vs. {hh['shap']['mean_real_cut_pct']:.0f}%",
          border=True,
          help=f"Average relative cut in failure probability when the advice is applied in the "
               f"simulator. Following SHAP made failures more likely on "
               f"{hh['shap']['worse_than_doing_nothing']} / {hh['episodes']} machines; "
               f"CausalTwin on {hh['causaltwin']['worse_than_doing_nothing']}.")
SF = D.load_json("stale_fix.json")["summary"]
k3.metric("Plant change caught (alarm)",
          f"{SF['twin_alarm']['detected_after_change']} / {SF['changing_machines']}", border=True,
          help=f"Median {SF['twin_alarm']['delay_steps_median']:.0f} steps after the change; the "
               f"changed mechanism was named on {SF['equation_blamed'].get('motor_temp', 0)}. A "
               f"monitor on the KPI alone caught {SF['kpi_alarm']['detected_after_change']}. "
               f"False alarms: {SF['twin_alarm']['false_alarm_unchanged_machines']} / "
               f"{SF['unchanged_machines']} machines that never change.")
k4.metric("Real data (AI4I): machines fixed", f"{H['ai4i_fixed']} / {H['ai4i_at_risk']}",
          border=True,
          help=f"AI4I 2020, checked on the published failure rules. The correlation rule "
               f"'reduce torque 10%' fixes {H['ai4i_naive']}.")

# ---------------------------------------------------------------- current state + quick access
C.section("Current state", f"The fitted twin for {D.REGIME_LABELS[R].lower()}, queried live.")
left, right = st.columns([2, 1], gap="large")
with left:
    p_base = D.baseline_risk(R)
    rec = D.cached_fix(R, 50)
    best = next((r for r in rec if r["fix"]), None)
    dreg = disc["regimes"][R]
    ss = dreg["stable_graph_score"]
    s1, s2, s3 = st.columns(3)
    with s1:
        C.stat("Failure risk per step", f"{100 * p_base:.0f}%",
               foot="Average P(failure) from the twin's failure model over this regime.",
               tone="warn" if p_base > 0.1 else "")
    with s2:
        if best:
            f = best["fix"]
            C.stat("Smallest fix for a 50% cut", f"{D.pretty(best['variable'])} {f['pct']:+.1f}%",
                   foot=f"Risk {100 * f['p_fail_before']:.1f}% → **{100 * f['p_fail_after']:.1f}%**")
        else:
            C.stat("Smallest fix for a 50% cut", "none", foot="No single setpoint reaches the target within ±30%.")
    with s3:
        C.stat("Discovered graph vs. truth", f"{ss['precision']:.2f} / {ss['recall']:.2f}",
               foot=f"Precision / recall of bootstrap-stable links. SHD {ss['shd_summary']}.",
               tone="good" if ss["precision"] >= 0.9 and ss["recall"] >= 0.9 else "")
    if R == 1:
        C.callout("Behaviour changed at t ≈ 2000", "The best lever switched from load to spindle speed",
                  "The coolant lost half its effect and spindle speed started heating the motor. The "
                  "plant-change alarm names the motor-temperature equation as the one that broke.",
                  tone="warn")
    else:
        C.callout("Watch out", f"Don't touch {D.pretty(truth['decoy'])}",
                  f"It rises with failures, so correlation and Granger flag it, but it has **no "
                  f"causal path** to {D.pretty(KPI)}. Correlation picked it on "
                  f"{hh['correlation']['picked_decoy']} / {hh['episodes']} machines; CausalTwin on "
                  f"{hh['causaltwin']['picked_decoy']}.", tone="bad")

    # failure probability over time (simulated plant)
    roll = df["fail_prob"].rolling(200, min_periods=1).mean().iloc[::5]
    fig = go.Figure(go.Scatter(x=roll.index, y=100 * roll.values, mode="lines", name="failure probability",
                               line=dict(color=theme.ACCENT_SOFT, width=2), fill="tozeroy",
                               fillcolor="rgba(99,102,241,0.10)",
                               hovertemplate="t = %{x}<br>%{y:.1f}%<extra></extra>"))
    reg = truth["regimes"][R]
    fig.add_vrect(x0=reg["t_start"], x1=reg["t_end"], fillcolor="rgba(129,140,248,0.06)", line_width=0)
    fig.add_vline(x=truth["regime_change_t"], line_dash="dash",
                  annotation_text="regime change", annotation_position="top left")
    fig.update_layout(title="Failure probability over time (200-step average)", showlegend=False,
                      yaxis_title="%", xaxis_title="time step")
    C.chart(fig, height=280)

with right:
    st.markdown("<div class='ct-eyebrow' style='color:#64748B'>Quick access</div>", unsafe_allow_html=True)
    st.page_link("views/action_plan.py", label="Action plan for this machine", icon=":material/task_alt:",
                 width="stretch")
    st.page_link("views/what_if.py", label="Try a what-if", icon=":material/tune:", width="stretch")
    st.page_link("views/recommendation.py", label="Find the smallest fix", icon=":material/recommend:",
                 width="stretch")
    st.page_link("views/explain.py", label="Explain one failure", icon=":material/manage_search:",
                 width="stretch")
    st.page_link("views/discovery.py", label="See the causal graph", icon=":material/hub:", width="stretch")
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    sc = D.load_json("scaling.json")["by_size"]
    big = max(sc, key=int)
    C.stat("Scales to", f"{big} sensors",
           foot=f"What-if answer in **{sc[big]['what_if_ms']:.1f} ms**, smallest fix in "
                f"**{sc[big]['smallest_fix_s'] * 1000:.0f} ms**. Graph discovery (offline) "
                f"{sc[big]['pcmci_s'] / 60:.0f} min on a CPU; FDR control keeps precision at "
                f"{sc[big]['precision_fdr']:.2f}.")

# ---------------------------------------------------------------- head-to-head chart
C.section("Does following each method's advice reduce failures?",
          "200 fresh simulated machines per condition. Each method picks one lever and direction, the "
          "change is fixed at 10% and applied in the simulator, which measures the real cut in failure "
          "probability. Higher is better.")
H2 = D.load_h2h()
meth = [("causaltwin", "CausalTwin", theme.ACCENT), ("granger", "Granger", "#64748B"),
        ("shap", "SHAP (XGBoost)", "#94A3B8"), ("correlation", "Correlation", "#475569"),
        ("random", "Random", "#334155")]
conds = list(H2)
fig = go.Figure()
for k, lab, col in meth:
    fig.add_bar(name=lab, x=conds, y=[H2[c][k]["mean_real_cut_pct"] for c in conds], marker_color=col,
                hovertemplate=f"{lab}<br>%{{x}}<br>real cut %{{y:.1f}}%<extra></extra>")
fig.add_scatter(name="Oracle (best possible)", x=conds, y=[H2[c]["oracle"]["mean_real_cut_pct"] for c in conds],
                mode="markers", marker=dict(symbol="line-ew-open", size=46, color=theme.TEXT,
                                            line=dict(width=2)),
                hovertemplate="Oracle<br>%{x}<br>%{y:.1f}%<extra></extra>")
fig.add_hline(y=0, line_color=theme.BORDER)
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, yaxis_title="mean real cut in failures (%)")
C.chart(fig, height=360, legend_bottom=True)
st.caption("Honest limits: the simulator is linear, which is what the twin assumes. In the held-out "
           "regime Granger ties CausalTwin. With the confounder hidden, CausalTwin's predicted cut is off "
           f"by {H2['regime 1, confounder hidden']['causaltwin_prediction_abs_error_pts_mean']:.0f} points "
           "on average, which is why the next-best experiment exists.")

# ---------------------------------------------------------------- evidence ledger
C.section("Evidence ledger", "Every evaluation behind the claims in this app, with its result. "
          "Weak spots are listed next to the wins.")
CF = D.load_json("counterfactual.json")["summary"]["load"]
SX = D.load_json("stress_experiment.json")["summary"]
XC = D.load_json("experiment_curve.json")["summary"]
T = D.load_json("tep.json")
tt = T["splits"]["test"]
rr = XC["decision_focused_vs_round-robin"]
C.ledger([
    ("good", "Head-to-head vs. correlation, Granger, SHAP",
     f"{3 * hh['episodes']} fresh simulated machines, three conditions",
     f"{hh['causaltwin']['matched_oracle']}/{hh['episodes']} best lever"),
    ("good", "Plant-change alarm",
     f"{SF['changing_machines']} changing + {SF['unchanged_machines']} unchanged machines",
     f"{SF['twin_alarm']['detected_after_change']} caught · {SF['twin_alarm']['false_alarm_unchanged_machines']} false"),
    ("good", "Counterfactual explanation of single failures",
     f"All {CF['failures']} failures of regime 1, 'load −10%'",
     f"pred {100 * CF['mean_predicted_p_avoided']:.0f}% vs real {100 * CF['actually_avoided_rate']:.0f}%"),
    ("good", "Decision-focused next experiment",
     f"{XC['machines']} machines, confounder hidden; better than round-robin on {rr['better_worse_tied'][0]}",
     f"p = {rr['wilcoxon_p']:.4f}"),
    ("warn", "Next-best experiment, stress test",
     f"{SX['machines']} fresh machines: rules out the decoy, but only a small average gain",
     f"{100 * SX['mean_real_cut_before']:.0f}% → {100 * SX['mean_real_cut_after']:.0f}% real cut"),
    ("good", "Real data: AI4I 2020", "Checked on the published failure rules",
     f"{H['ai4i_fixed']}/{H['ai4i_at_risk']} fixed (corr. {H['ai4i_naive']})"),
    ("warn", "Tennessee Eastman root cause",
     f"{tt['faults']} faults, 52 variables; ties the first-alarm rule at 3 h, behind at longer windows",
     f"top-3 {tt['summary']['causal']['top3']}/{tt['faults']}"),
])
