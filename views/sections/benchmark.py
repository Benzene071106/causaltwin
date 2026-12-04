"""Benchmark: CausalTwin against the usual methods, plus the evidence ledger and scaling.
Every number is read from results/."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ctui import components as C
from ctui import data as D
from ctui import theme

H = D.headline()
hh = H["h2h"]
SF = D.load_json("stale_fix.json")["summary"]
HP = D.load_json("head_to_head_plants.json")["summary"]
HP1, HP2, HPH = HP["regime 1"], HP["regime 2"], HP["regime 1, confounder hidden"]
AB = D.load_json("alarm_baselines.json")["results"]["full-size change (stale_fix seeds)"]

C.page_header("Evidence", "Benchmark",
              "Does following each method's advice actually reduce failures? Tested on our simulator, where the "
              "right answer is known, and on the synthetic AI4I dataset. None of it is real plant data.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Best lever picked, 200 different plants",
          f"{HP1['causaltwin']['matched_oracle']} / {HP1['episodes']}", border=True,
          help=f"200 simulated plants with the same causal structure and different coefficients. Each "
               f"method picks one 10% change; the simulator judges it. SHAP on an XGBoost failure model: "
               f"{HP1['shap']['matched_oracle']}, Granger: {HP1['granger']['matched_oracle']}, correlation: "
               f"{HP1['correlation']['matched_oracle']}. On one plant with 200 noise draws: "
               f"{hh['causaltwin']['matched_oracle']} / {hh['episodes']}.")
k2.metric("Real cut in failures: CausalTwin vs. SHAP",
          f"{hh['causaltwin']['mean_real_cut_pct']:.0f}% vs. {hh['shap']['mean_real_cut_pct']:.0f}%",
          border=True,
          help=f"Average relative cut in failure probability when the advice is applied in the "
               f"simulator. Following SHAP made failures more likely on "
               f"{hh['shap']['worse_than_doing_nothing']} / {hh['episodes']} machines; "
               f"CausalTwin on {hh['causaltwin']['worse_than_doing_nothing']}.")
k3.metric("Plant change caught (alarm)",
          f"{SF['twin_alarm']['detected_after_change']} / {SF['changing_machines']}", border=True,
          help=f"Simulated. Median {SF['twin_alarm']['delay_steps_median']:.0f} steps after the change. A monitor "
               f"of every sensor's level caught {AB['levels_window']['caught']}, the KPI alone "
               f"{SF['kpi_alarm']['detected_after_change']}. On simulated engine wear (NASA C-MAPSS) a level "
               f"monitor does as well or better; see Beyond the simulator. False alarms: "
               f"{SF['twin_alarm']['false_alarm_unchanged_machines']} / {SF['unchanged_machines']}.")
k4.metric("AI4I (synthetic): at-risk rows fixed", f"{H['ai4i_fixed']} / {H['ai4i_at_risk']}",
          border=True,
          help=f"AI4I 2020 is a synthetic dataset; fixes are checked on its generator's published failure rules. The correlation rule "
               f"'reduce torque 10%' fixes {H['ai4i_naive']}.")

C.section("Head-to-head: real cut in failures",
          "One simulated plant, 200 noise draws per condition (seeds never used before). Each method picks one lever "
          "and a direction; the change is fixed at 10% and applied in the simulator, which measures the real "
          "cut in failure probability. SHAP = TreeSHAP on an XGBoost failure classifier. Higher is better.")
H2 = D.load_h2h()
meth = [("causaltwin", "CausalTwin", theme.ACCENT), ("granger", "Granger", "#7A8396"),
        ("shap", "SHAP (XGBoost)", "#5B6475"), ("correlation", "Correlation", "#454C5A"),
        ("random", "Random", "#323845")]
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

meth_t = [("correlation", "Correlation"), ("granger", "Granger"), ("shap", "SHAP"),
          ("causaltwin", "CausalTwin"), ("random", "Random"), ("oracle", "Oracle (best)")]
h_rows = []
for cond, r in H2.items():
    row = {"condition": cond}
    for k, lab in meth_t:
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
           f"(1 point when it is measured), which is why the next-best experiment exists.")

HS = D.load_json("head_to_head_sealed.json")
HS1 = HS["summary"]["regime 1 (method built here)"]
HS2 = HS["summary"]["regime 2 (held out)"]
C.callout("Sealed re-run", f"Same result on {HS1['episodes']} noise seeds nobody had looked at",
          f"After the method was frozen (commit {HS['method_commit'][:7]}), the same protocol ran **once** on new "
          f"seeds {HS['seeds'][0]}–{HS['seeds'][1]}. CausalTwin: best lever "
          f"**{HS1['causaltwin']['matched_oracle']}/{HS1['episodes']}**, real cut "
          f"**{HS1['causaltwin']['mean_real_cut_pct']:.0f}%** (SHAP {HS1['shap']['mean_real_cut_pct']:.0f}%, worse "
          f"than doing nothing on {HS1['shap']['worse_than_doing_nothing']}). Held-out regime: "
          f"{HS2['causaltwin']['mean_real_cut_pct']:.0f}% (Granger ties again). Nothing was re-tuned.",
          tone="good")
C.callout("Different plants", f"{HP1['causaltwin']['matched_oracle']} / {HP1['episodes']} on 200 different plants, not 200 / 200",
          f"The runs above use one plant with different noise. Re-run once on 200 plants with the same causal "
          f"structure and coefficients drawn per plant (rules written down first), so the best lever changes "
          f"from plant to plant. CausalTwin picked it on **{HP1['causaltwin']['matched_oracle']}/{HP1['episodes']}** "
          f"(regime 2: {HP2['causaltwin']['matched_oracle']}, confounder hidden: {HPH['causaltwin']['matched_oracle']}); "
          f"SHAP {HP1['shap']['matched_oracle']}, Granger {HP1['granger']['matched_oracle']}, correlation "
          f"{HP1['correlation']['matched_oracle']}. It never made failures worse. Limit: every plant shares the "
          "demo plant's structure.", tone="good")

l1, l2 = st.columns([2, 1], gap="large")
with l1:
    C.section("Evidence ledger", "Every evaluation behind the claims in this app. Weak spots are listed next "
              "to the wins.")
    CF = D.load_json("counterfactual.json")["summary"]["load"]
    FX = D.load_json("fix_checks.json")["summary"]
    SX = D.load_json("stress_experiment.json")["summary"]
    XC = D.load_json("experiment_curve.json")["summary"]
    tt = D.load_json("tep.json")["splits"]["test"]
    rr = XC["decision_focused_vs_round-robin"]
    CM2A, CM2B = (v["summary"] for v in D.load_json("cmapss_v2.json")["sealed"].values())
    CH = D.load_json("chambers.json")
    CHg, CHe = CH["graph_summary"], CH["effect_summary"]
    LT = D.load_json("chambers_lt.json")
    LTg, LTe = LT["graph_summary"], LT["effect_summary"]
    C.ledger([
        ("good", "Head-to-head vs. correlation, Granger, SHAP",
         f"One simulated plant, {hh['episodes']} noise draws per condition, three conditions",
         f"{hh['causaltwin']['matched_oracle']}/{hh['episodes']} best lever"),
        ("good", "Head-to-head on 200 different plants",
         "Coefficients drawn per plant, same structure; run once",
         f"{HP1['causaltwin']['matched_oracle']}/{HP1['episodes']} best lever"),
        ("good", "Sealed re-run on unseen seeds",
         f"Method frozen, then run once: seeds {HS['seeds'][0]}–{HS['seeds'][1]}",
         f"{HS1['causaltwin']['matched_oracle']}/{HS1['episodes']} best lever"),
        ("good", "Refutation checks on the recommended lever",
         f"{FX['machines']} noise draws of the simulated plant; a fluke link on 300 steps is the negative control",
         f"{FX['real_levers_survived'][0]}/{FX['real_levers_survived'][1]} real pass · "
         f"{FX['fluke_link_flagged']}/{FX['machines']} flukes caught"),
        ("good", "Combined fix (three setpoints together)",
         f"{FX['machines']} noise draws, 50% target: largest move {FX['combined_largest_move_pct_mean']:.1f}% "
         f"vs {FX['single_fix_pct_mean']:.1f}% on one setpoint",
         f"pred {FX['combined_predicted_cut_pct_mean']:.0f}% vs real {FX['combined_real_cut_pct_mean']:.0f}%"),
        ("good", "Plant-change alarm",
         f"Simulated: {SF['changing_machines']} changing + {SF['unchanged_machines']} unchanged; level monitor "
         f"{AB['levels_window']['caught']}, KPI monitor {SF['kpi_alarm']['detected_after_change']}",
         f"{SF['twin_alarm']['detected_after_change']} caught · {SF['twin_alarm']['false_alarm_unchanged_machines']} false"),
        ("good", "Counterfactual explanation of single failures",
         f"{CF['failures']} of regime 1's {D.n_failures(0)} failures (all after the first 100 steps), 'load −10%'",
         f"pred {100 * CF['mean_predicted_p_avoided']:.0f}% vs real {100 * CF['actually_avoided_rate']:.0f}%"),
        ("good", "Decision-focused next experiment",
         f"{XC['machines']} machines, confounder hidden; better than round-robin on {rr['better_worse_tied'][0]}",
         f"p = {rr['wilcoxon_p']:.4f}"),
        ("warn", "Next-best experiment, stress test",
         f"{SX['machines']} noise draws: rules out the decoy, but only a small average gain",
         f"{100 * SX['mean_real_cut_before']:.0f}% → {100 * SX['mean_real_cut_after']:.0f}% real cut"),
        ("good", "AI4I 2020 (synthetic)", "Checked on its generator's published failure rules",
         f"{H['ai4i_fixed']}/{H['ai4i_at_risk']} fixed (corr. {H['ai4i_naive']})"),
        ("bad", "NASA C-MAPSS engine wear (external simulator)",
         "Pre-registered, sealed sets run once; a sensor-level monitor is as good or better",
         f"{CM2A['ours']['caught']} vs {CM2A['baseline']['caught']} · {CM2B['ours']['caught']} vs {CM2B['baseline']['caught']} engines"),
        ("bad", "Causal Chambers wind tunnel (real lab hardware, not a plant)",
         f"Pre-registered, run once on 16 real runs; best lever vs real experiments: correlation "
         f"{100 * CHe['corr_slope']['I3_best_lever']:.0f}%; graph F1 ties Granger, below 'every lever "
         f"affects every sensor' {CHg['knowledge_only']['f1']:.2f}",
         f"best lever {100 * CHe['twin_M2']['I3_best_lever']:.0f}% · graph F1 {CHg['twin_M2']['f1']:.2f}"),
        ("bad", "Causal Chambers light tunnel (real lab hardware, not a plant)",
         f"Pre-registered, run once; the light responds within one sample and the app learns only delayed "
         f"links. Correlation picks the best lever {100 * LTe['corr_slope']['I3_best_lever']:.0f}%; a same-step "
         f"variant (not in the app) {100 * LTe['same_step_variant_C']['I3_best_lever']:.0f}%",
         f"best lever {100 * LTe['twin_M2']['I3_best_lever']:.0f}% · graph F1 {LTg['twin_M2']['f1']:.2f}"),
        ("warn", "Tennessee Eastman root cause",
         f"{tt['faults']} faults, 52 variables; ties the first-alarm rule at 3 h, behind at longer windows",
         f"top-3 {tt['summary']['causal']['top3']}/{tt['faults']}"),
    ])
with l2:
    C.section("Scale")
    sc = D.load_json("scaling.json")["by_size"]
    big = max(sc, key=int)
    C.stat("Tested up to", f"{big} sensors",
           foot=f"What-if answer in **{sc[big]['what_if_ms']:.1f} ms**, smallest fix in "
                f"**{sc[big]['smallest_fix_s'] * 1000:.0f} ms**. Graph discovery (offline) "
                f"{sc[big]['pcmci_s'] / 60:.0f} min on a CPU; FDR control keeps precision at "
                f"{sc[big]['precision_fdr']:.2f}.")
