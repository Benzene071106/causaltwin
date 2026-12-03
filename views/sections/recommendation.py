"""Intervention advisor: the smallest fix that reaches a target, why it works, how sure the twin
is, what else would work, and how it held up on the plant. Every number is the twin's own
output (twin.smallest_fix, effect_interval, what_if) or read from results/."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from causaltwin import twin
from ctui import components as C
from ctui import data as D
from ctui import insight as I
from ctui import theme

df, truth, disc, dyn, recj = D.load()
UNITS, KPI = truth["units"], truth["kpi"]
R = D.regime()
rreg = recj["regimes"][R]
scm, fm, seg = D.fitted_twin(R)
p_base = D.baseline_risk(R)

C.page_header("Decide", "Intervention advisor",
              "Set a target cut in failure probability. The engine searches every actionable setpoint "
              "within ±30% and returns the smallest change that reaches it, with a 90% range, then tries "
              "several setpoints together. If nothing reaches the target, it says so: call maintenance.",
              badges=[(D.REGIME_SHORT[R], "accent")])

with st.container(border=True):
    target = st.slider("Target: cut failure probability by", 10, 80, 50, 5, format="%d%%",
                       help="The advisor looks for the smallest single setpoint change that reaches this cut.")
with st.spinner("Searching for the smallest fix…"):
    rec = D.cached_fix(R, target)
best = next((r for r in rec if r["fix"]), None)
plan = D.cached_plan(R, target)

# ================================================================ recommendation
C.section("Recommendation", "The cheapest change is the smallest one: it moves the machine least from its "
          "normal operating point.")
h1, h2 = st.columns([1.3, 1], gap="medium")
with h1:
    if best:
        f = best["fix"]
        iv = D.cached_interval(R, best["variable"], f["pct"])
        rel = 100 * f["rel_reduction"]
        verb = "Reduce" if f["pct"] < 0 else "Increase"
        C.fix_card(f"Target: {target}% cut · recommended", f"{verb} {D.pretty(best['variable'])} by {abs(f['pct']):.1f}%",
                   f"{twin.sentence(rec, UNITS).rstrip('.')}. Uncertainty: the cut in failure probability is **{100 * iv['low']:.0f}–"
                   f"{100 * iv['high']:.0f}%** in 90% of {iv['B']} refits of the twin on resampled data "
                   f"(block bootstrap).",
                   f"{100 * f['p_fail_before']:.1f}%", f"{100 * f['p_fail_after']:.1f}%", f"−{rel:.0f}%",
                   "<div style='font-size:0.75rem;color:#9BA3B4'>Cut in failure risk: estimate, 90% range, and "
                   "your target (dashed)</div>"
                   + C.range_bar(100 * iv["low"], rel, 100 * iv["high"], 100, target=target))
    else:
        kind = plan["plan"]["kind"]
        C.callout(f"Target: {target}% cut",
                  "Change several setpoints together" if kind == "combined" else "Call maintenance",
                  plan["sentence"], tone="warn" if kind == "combined" else "bad")
with h2:
    if best:
        f = best["fix"]
        lo_ok = iv["low"] >= target / 100
        conf_txt = ("the whole 90% range clears the target" if lo_ok else
                    "the 90% range dips below the target")
        rows = [("Change", D.pct_label(best["variable"], f["pct"])),
                ("Size of change (cost proxy)", f"{abs(f['pct']):.1f}% of nominal"),
                ("Risk reduction", f"{100 * f['p_fail_before']:.1f}% → {100 * f['p_fail_after']:.1f}%"),
                ("Confidence", f"{100 * iv['low']:.0f}–{100 * iv['high']:.0f}% cut, 90% range"),
                ("Bootstrap refits", f"{iv['B']}")]
        paths = twin.causal_paths(scm, best["variable"], KPI)
        mx = max((abs(p["effect"]) for p in paths), default=1)
        why = "".join(C.path_row(p["nodes"], KPI, p["effect"], mx) for p in paths)
        C.card("Why it works", C.kv(rows) + "<div style='height:0.6rem'></div>"
               "<div style='font-size:0.78rem;color:#9BA3B4'>Causal paths from this lever to the failure "
               "(sign = direction of the effect per unit raise):</div>" + why,
               C.badge("confident" if lo_ok else "uncertain", "good" if lo_ok else "warn"))
        st.caption(f"Confidence: {conf_txt}.")

# ================================================================ several setpoints together
C.section("Several setpoints at once",
          "Every setpoint moves by the same smallest %, each in the direction that lowers the risk. Use it "
          "when one setpoint cannot reach the target, or when several small moves are easier than one big one.")
crows = []
for c in plan["combos"]:
    f = c["fix"]
    crows.append({
        "setpoints": " + ".join(D.pretty(v) for v in c["levers"]),
        "change each": (", ".join(f"{D.pretty(v)} {p:+.1f}%" for v, p in f["moves"].items())
                        if f else "not reachable within ±30%"),
        "largest single move": f"{f['pct_each']:.1f}%" if f else "—",
        "failure prob after": f"{100 * f['p_fail_after']:.1f}%" if f else "—",
        "best possible at ±30% each": f"{100 * c['rel_reduction_at_max_change']:.0f}% lower",
    })
if crows:
    st.dataframe(pd.DataFrame(crows), hide_index=True, width="stretch")
    if best and plan["plan"]["gentler"]:
        st.caption(f":material/call_split: {plan['sentence']}")
else:
    C.empty("Only one setpoint moves the failure risk here, so there is nothing to combine.")

# ================================================================ alternatives
C.section("Every option", "Smallest change per setpoint, and the most each can do at ±30%.")
a1, a2 = st.columns([1, 1.1], gap="medium")
with a1:
    vals = [(D.pretty(r["variable"]), 100 * r["rel_reduction_at_max_change"], r) for r in rec]
    vals.sort(key=lambda x: x[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v, _ in vals], y=[n for n, _, _ in vals], orientation="h",
        marker_color=[theme.ACCENT if v >= target else theme.BASELINE for _, v, _ in vals],
        text=[f"{v:.0f}%" for _, v, _ in vals], textposition="outside", cliponaxis=False,
        textfont=dict(family=theme.MONO, size=11, color=theme.TEXT_MUTED),
        hovertemplate="%{y}: %{x:.0f}% lower at ±30%<extra></extra>"))
    fig.add_vline(x=target, line_dash="dash", line_color=theme.TEXT_MUTED,
                  annotation_text=f"target {target}%", annotation_position="top")
    fig.update_layout(title="Best possible cut at ±30%", xaxis=dict(title="% lower failure probability",
                                                                     ticksuffix="%"), bargap=0.45)
    C.chart(fig, height=110 + 52 * len(vals))
with a2:
    rows = []
    for r in rec:
        f = r["fix"]
        rows.append({
            "setpoint": D.pretty(r["variable"]),
            "smallest change that reaches target": D.pct_label(r["variable"], f["pct"]) if f else "not reachable within ±30%",
            "failure prob after": f"{100 * f['p_fail_after']:.1f}%" if f else "—",
            "best possible at ±30%": f"{100 * r['rel_reduction_at_max_change']:.0f}% lower",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ================================================================ dose-response
C.section("Dose-response", "Predicted failure risk if only one lever changes, everything else as now. The "
          "dashed line is the risk your target asks for; the green marker is that lever's smallest change "
          "reaching it.")
grid, curves = I.dose_response(R)
levers = list(curves)
goal = 100 * p_base * (1 - target / 100)
ncol = 2
nrow = (len(levers) + 1) // ncol
fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=[D.pretty(v) + (" · not a cause" if v == truth["decoy"] else "")
                                                          for v in levers],
                    horizontal_spacing=0.08, vertical_spacing=0.16, shared_yaxes=True)
ymax = max(max(c) for c in curves.values()) * 1.08
byvar = {r["variable"]: r for r in rec}
for i, v in enumerate(levers):
    rr, cc = i // ncol + 1, i % ncol + 1
    col = theme.BASELINE if v == truth["decoy"] else theme.ACCENT
    fig.add_trace(go.Scatter(x=grid, y=curves[v], mode="lines", line=dict(color=col, width=2.2, shape="spline"),
                             name=D.pretty(v), showlegend=False,
                             hovertemplate=f"{D.pretty(v)} %{{x:+.1f}}%<br>risk %{{y:.1f}}%<extra></extra>"),
                  row=rr, col=cc)
    fig.add_hline(y=goal, line_dash="dash", line_color=theme.BAD, line_width=1, row=rr, col=cc)
    fig.add_vline(x=0, line_color=theme.BORDER, line_width=1, row=rr, col=cc)
    fig.add_trace(go.Scatter(x=[0], y=[100 * p_base], mode="markers", showlegend=False,
                             marker=dict(color=theme.TEXT, size=8, line=dict(color=theme.CARD, width=2)),
                             hovertemplate=f"now: {100 * p_base:.1f}%<extra></extra>"), row=rr, col=cc)
    fx = byvar.get(v, {}).get("fix")
    if fx:
        fig.add_trace(go.Scatter(x=[fx["pct"]], y=[100 * fx["p_fail_after"]], mode="markers+text",
                                 text=[f"{fx['pct']:+.1f}%"], textposition="top center",
                                 textfont=dict(family=theme.MONO, size=10.5, color=theme.GOOD), showlegend=False,
                                 marker=dict(color=theme.GOOD, size=10, line=dict(color=theme.CARD, width=2)),
                                 hovertemplate="smallest fix %{x:+.1f}% → %{y:.1f}%<extra></extra>"),
                      row=rr, col=cc)
    fig.update_xaxes(ticksuffix="%", range=[min(grid) - 1, max(grid) + 1], row=rr, col=cc)
    fig.update_yaxes(range=[0, ymax], ticksuffix="%", row=rr, col=cc)
fig.update_annotations(font=dict(size=12, color=theme.TEXT, family=theme.FONT), xanchor="left", x=None)
for k, ann in enumerate(fig.layout.annotations[:len(levers)]):
    ann.update(x=fig.layout[f"xaxis{'' if k == 0 else k + 1}"].domain[0])
fig.update_layout(hovermode="closest", margin=dict(t=40))
C.chart(fig, height=250 * nrow + 40)
st.caption(f"Change from nominal on the horizontal axis (−30% to +30%). Red dashed line: {goal:.1f}% risk, a "
           f"{target}% cut from {100 * p_base:.1f}%. Computed live by the twin (what-if per lever).")

# ================================================================ verification
C.section("Checked against the simulator",
          "Recommendation applied to the simulated machine, same noise. Precomputed for the 50% target.")
if target == 50:
    chk = rreg["simulator_check"]
    v1, v2 = st.columns([1.35, 1], gap="medium")
    with v1:
        names = [D.pretty(c["variable"]) + f" {c['pct']:+.1f}%" for c in chk]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[100 * c["predicted_rel_reduction"] for c in chk], y=names, mode="markers", name="twin predicted (90% range)",
            marker=dict(color=theme.ACCENT, size=12, symbol="diamond", line=dict(color=theme.CARD, width=2)),
            error_x=dict(type="data", symmetric=False, color=theme.ACCENT_SOFT, thickness=2, width=6,
                         array=[100 * (c["interval_90"][1] - c["predicted_rel_reduction"]) for c in chk],
                         arrayminus=[100 * (c["predicted_rel_reduction"] - c["interval_90"][0]) for c in chk]),
            hovertemplate="%{y}<br>predicted %{x:.1f}%<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[100 * c["simulated_rel_reduction"] for c in chk], y=names, mode="markers", name="observed on the plant",
            marker=dict(color=theme.GOOD, size=11, line=dict(color=theme.CARD, width=2)),
            hovertemplate="%{y}<br>observed %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=50, line_dash="dash", line_color=theme.TEXT_FAINT, annotation_text="target 50%",
                      annotation_position="top")
        fig.update_layout(title="Predicted vs observed cut in failure risk",
                          xaxis=dict(title="cut in failure probability (%)", ticksuffix="%"),
                          yaxis=dict(title=None, autorange="reversed"))
        C.chart(fig, height=300, legend_bottom=True)
    with v2:
        sc = D.sim_check(R)
        nul = ", ".join(D.pretty(c["variable"]) for c in sc["null"])
        C.stat("Simulator result inside the 90% range", f"{sc['inside']} / {sc['n']}",
               tone="good" if sc["inside"] == sc["n"] else "warn",
               foot="Each recommended change was applied to the simulated plant with the same random noise."
                    + (f" Not counted: {nul}, which the twin says does nothing (predicted 0%, and the plant "
                       "agreed)." if nul else ""))
        C.stat("Largest prediction error", f"{sc['err_pts']:.1f}", unit="pts",
               foot="Twin's predicted cut minus the cut the plant actually showed (same number as the top bar).")
    chk_df = pd.DataFrame(chk)
    chk_df["predicted"] = [f"{100 * p:.1f}%  ({100 * lo:.0f}–{100 * hi:.0f}%)"
                           for p, (lo, hi) in zip(chk_df["predicted_rel_reduction"], chk_df["interval_90"])]
    chk_df["simulator"] = (100 * chk_df["simulated_rel_reduction"]).round(1).astype(str) + "%"
    chk_df["setpoint"] = chk_df["variable"].map(D.pretty)
    chk_df["change"] = chk_df["pct"].map(lambda x: f"{x:+.1f}%")
    chk_df["inside 90% range"] = chk_df["simulated_inside_interval"].map({True: "yes", False: "no"})
    with st.expander("Verification table", icon=":material/table_rows:"):
        st.dataframe(chk_df[["setpoint", "change", "predicted", "simulator", "inside 90% range"]],
                     hide_index=True, width="stretch")
else:
    C.empty(f"The simulator check is precomputed for a **50%** target. You picked {target}%; set the "
            "slider to 50% to see it.")

# ================================================================ vs predictive baselines
C.section("Would a predictive model have advised the same?",
          "One simulated plant, 200 noise draws (and a re-run on 200 different plants on the Evidence page): each method picks one lever and direction, the change is fixed at 10%, and "
          "the simulator measures the real cut. Full results on the Evidence page.")
H2 = D.load_h2h()
cond = "regime 1 (method built here)" if R == 0 else "regime 2 (held out)"
hh = H2[cond]
meth = [("causaltwin", "CausalTwin (causal)", theme.ACCENT), ("shap", "SHAP on XGBoost (predictive)", theme.BASELINE),
        ("granger", "Granger", theme.BASELINE), ("correlation", "Correlation", theme.BASELINE)]
b1, b2 = st.columns([1.35, 1], gap="medium")
with b1:
    fig = go.Figure(go.Bar(
        y=[m[1] for m in meth], x=[hh[k]["mean_real_cut_pct"] for k, _, _ in meth], orientation="h",
        marker_color=[c for _, _, c in meth], text=[f"{hh[k]['mean_real_cut_pct']:.0f}%" for k, _, _ in meth],
        textposition="outside", cliponaxis=False, textfont=dict(family=theme.MONO, size=11, color=theme.TEXT_MUTED),
        customdata=[[hh[k]["worse_than_doing_nothing"], hh[k]["matched_oracle"]] for k, _, _ in meth],
        hovertemplate="%{y}<br>mean real cut %{x:.1f}%<br>made it worse on %{customdata[0]} / "
                      f"{hh['episodes']}<br>best lever on %{{customdata[1]}} / {hh['episodes']}<extra></extra>"))
    fig.add_vline(x=hh["oracle"]["mean_real_cut_pct"], line_dash="dot", line_color=theme.TEXT_MUTED,
                  annotation_text="best possible", annotation_position="top")
    fig.update_layout(title=f"Mean real cut in failures · {cond}", xaxis=dict(ticksuffix="%", title=None),
                      yaxis=dict(autorange="reversed", title=None), bargap=0.45)
    C.chart(fig, height=280)
with b2:
    C.ledger([("good" if hh[k]["worse_than_doing_nothing"] == 0 else "bad", lab,
               f"best lever on {hh[k]['matched_oracle']} of {hh['episodes']} machines",
               f"worse on {hh[k]['worse_than_doing_nothing']}") for k, lab, _ in meth])
    st.page_link("views/evidence.py", label="See the full benchmark", icon=":material/verified:", width="stretch")
