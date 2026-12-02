"""Causal discovery: causes vs. correlations, graph quality, head-to-head, discovered graph."""
import pandas as pd
import streamlit as st

from ctui import components as C
from ctui import data as D

df, truth, disc, dyn, recj = D.load()
V, KPI = truth["variables"], truth["kpi"]
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
dreg = disc["regimes"][R]

C.page_header("Causal engine", "Causal discovery",
              "Causes, not correlations. PCMCI learns which sensor drives which, with time lags, and "
              "a 100-run bootstrap keeps only the links that hold up. Scored against the simulator's "
              "known ground truth.",
              badges=[(D.REGIME_SHORT[R], "accent"), (f"α = {disc['alpha']} · max lag {disc['tau_max']}", "")])

# ---------------------------------------------------------------- quality metrics
s, ss = dreg["pcmci_score"], dreg["stable_graph_score"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Precision", f"{ss['precision']:.2f}", help="Edges found in ≥90% of bootstrap runs", border=True)
m2.metric("Recall", f"{ss['recall']:.2f}", border=True)
m3.metric("SHD", ss["shd_summary"], help="Structural Hamming distance, 0 = identical", border=True)
m4.metric("PCMCI runtime", f"{dreg['runtime_s']['pcmci']} s", border=True,
          help=f"Single PCMCI run: precision {s['precision']:.2f}, recall {s['recall']:.2f}.")
st.caption(f"Bootstrap-stable graph (≥90% of {disc['bootstrap_samples']} block resamples) vs. all lagged "
           f"links of the ground truth.")

# ---------------------------------------------------------------- graph + method table
g1, g2 = st.columns([1, 1], gap="large")
with g1:
    C.section("Discovered causal graph", "Bootstrap-stable links. Hover a node for its role.")
    edges = [{"source": e["source"], "target": e["target"], "lag": e["lag"],
              "weight": scm.coefs.get((e["source"], e["target"], e["lag"]), 0.0),
              "confidence": e["confidence"]}
             for e in dreg["bootstrap_confidence"] if e["confidence"] >= 0.9 and not e["self_lag"]]
    C.chart(D.cached_graph(edges, ""), height=470)
    C.graph_legend()
with g2:
    C.section(f"Direct causes of {D.pretty(KPI)}", "Three methods vs. the ground truth. Shaded cells disagree "
              "with the truth.")
    kp = dreg["kpi_parents"]
    rows = []
    for v in [x for x in V if x != KPI]:
        name = f"{D.pretty(v)} (decoy)" if v == truth["decoy"] else D.pretty(v)
        rows.append({"sensor": name,
                     "truth": "cause" if v in kp["truth"] else "—",
                     "correlation": "cause" if v in kp["lagged_corr"] else "—",
                     "Granger": "cause" if v in kp["granger"] else "—",
                     "CausalTwin": "cause" if v in kp["pcmci"] else "—"})
    tdf = pd.DataFrame(rows)

    def _mark(col):
        return [("background-color: rgba(239,68,68,0.20); color: #FCA5A5"
                 if (val == "cause") != (t == "cause") else "")
                for val, t in zip(col, tdf["truth"])]

    st.dataframe(tdf.style.apply(_mark, subset=["correlation", "Granger", "CausalTwin"]),
                 hide_index=True, width="stretch")
    C.callout("Why it matters", f"{D.pretty(truth['decoy'])} is a decoy",
              f"Correlation and Granger both flag **{D.pretty(truth['decoy'])}**, a fan that only spins up "
              f"when the shop floor is hot. Changing it would do nothing. CausalTwin conditions on "
              f"{D.pretty(truth['confounder'])} and rejects it.", tone="warn")

# ---------------------------------------------------------------- head-to-head
st.divider()
C.section("Head-to-head: does following each method's advice reduce failures?",
          "200 fresh simulated machines per condition (seeds never used before). Each method picks one "
          "lever and a direction; the change is fixed at 10% and applied in the simulator, which measures "
          "the real cut in failure probability. SHAP = TreeSHAP on an XGBoost failure classifier, the "
          "usual explainable-maintenance recipe.")
H2 = D.load_h2h()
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
           f"(1 point when it is measured), which is why the next-best experiment exists.")
