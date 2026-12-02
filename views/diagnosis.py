"""Diagnosis: the main page. What is going wrong, why, and the smallest change that fixes it.
Everything is computed live by the fitted causal twin or read from results/."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin import twin
from causaltwin.viz import NEG_COLOR, POS_COLOR
from ctui import components as C
from ctui import data as D
from ctui import theme

df, truth, disc, dyn, recj = D.load()
KPI, UNITS = truth["kpi"], truth["units"]
CANDIDATES = D.candidates()
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
rreg = recj["regimes"][R]
reg = truth["regimes"][R]

C.page_header(
    "Diagnosis", "Machine diagnosis",
    f"What is going wrong, **why** it is happening, and the **smallest change that fixes it**. "
    f"Computed live by the causal twin from the machine's sensor data.",
    badges=[(D.REGIME_SHORT[R], "accent"), ("Simulated machine", "")])

# ================================================================ 1 problem
p_base = D.baseline_risk(R)
fails = seg["failure"].to_numpy()
fail_pos = [i for i, f in enumerate(fails) if f == 1]
C.section("The problem", f"Failures are {D.pretty(KPI)} events: the bearing is overloaded and the "
          "machine has to stop.", step=1)
s1, s2, s3 = st.columns(3)
with s1:
    C.stat("Failure risk per step", f"{100 * p_base:.0f}%", tone="bad" if p_base >= 0.1 else "warn",
           foot="Average chance of a failure at any step in this period, from the twin's failure model.")
with s2:
    C.stat("Failures in this period", f"{len(fail_pos)}", unit=f"of {len(seg):,} steps",
           foot=f"t = {reg['t_start']}–{reg['t_end']}.")
with s3:
    if fail_pos:
        C.stat("Most recent failure", f"t = {reg['t_start'] + fail_pos[-1]}",
               foot=f"{100 * len(fail_pos) / len(seg):.1f}% of steps in this period end in a failure.")
    else:
        C.stat("Most recent failure", "none")
if R == 1:
    SF = D.load_json("stale_fix.json")["summary"]
    C.callout("Something changed at t ≈ 2000", "The coolant lost half its effect",
              "Spindle speed now also heats the motor. The twin's change alarm flags this by watching which "
              f"equation stops fitting: it is the motor-temperature equation (named correctly on "
              f"{SF['equation_blamed'].get('motor_temp', 0)} of {SF['changing_machines']} test machines). "
              "The fix below is re-planned for the new behaviour.", tone="warn")

roll = df["fail_prob"].rolling(200, min_periods=1).mean().iloc[::5]
fig = go.Figure(go.Scatter(x=roll.index, y=100 * roll.values, mode="lines", name="failure probability",
                           line=dict(color=theme.ACCENT_SOFT, width=2), fill="tozeroy",
                           fillcolor="rgba(99,102,241,0.10)",
                           hovertemplate="t = %{x}<br>%{y:.1f}%<extra></extra>"))
fig.add_vrect(x0=reg["t_start"], x1=reg["t_end"], fillcolor="rgba(129,140,248,0.07)", line_width=0,
              annotation_text="period diagnosed", annotation_position="top left")
fig.add_vline(x=truth["regime_change_t"], line_dash="dash")
fig.update_layout(title="Failure probability over time (200-step average)", showlegend=False,
                  yaxis_title="%", xaxis_title="time step")
C.chart(fig, height=260)

# ================================================================ 2 why
C.section("Why it is happening", "The causes the engine found in the data, and how strongly each setpoint "
          "pushes the failure risk. A setpoint can only matter if a causal path runs from it to "
          f"{D.pretty(KPI)}.", step=2)
w1, w2 = st.columns([1, 1], gap="large")
with w1:
    rows = []
    for v in CANDIDATES:
        wi = twin.what_if(scm, fm, seg[KPI], KPI, {v: twin.to_model_delta(v, 10.0, UNITS)})
        rows.append((D.pretty(v) + (" (decoy)" if v == truth["decoy"] else ""), -100 * wi["abs_reduction"]))
    rows.sort(key=lambda x: abs(x[1]))
    fig = go.Figure(go.Bar(x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h",
                           marker_color=[NEG_COLOR if r[1] > 0 else POS_COLOR for r in rows],
                           hovertemplate="%{y}: %{x:+.1f} pts<extra></extra>"))
    fig.add_vline(x=0, line_color=theme.BORDER)
    fig.update_layout(title="Change in failure risk if a setpoint is raised 10%",
                      xaxis_title="percentage points (orange = more failures, blue = fewer)", bargap=0.45)
    C.chart(fig, height=290)
with w2:
    with st.container(border=True):
        st.markdown("**Causal paths to the failure**")
        for v in CANDIDATES:
            badge = (":green[:material/check_circle:]" if abs(twin.total_effect(scm, v, KPI)) > 0.05
                     else ":gray[:material/block:]")
            st.markdown(f"{badge} {twin.explain(scm, v, KPI)}")
if fail_pos:
    last = [i for i in fail_pos if i >= 40]
    if last:
        with st.spinner("Explaining the most recent failure…"):
            ex = D.explain_one(R, last[-1])
        C.callout(f"Most recent failure, t = {ex['t_abs']}", "What caused it", ex["sentence"])
C.callout("Not a cause", f"{D.pretty(truth['decoy'])} rises with failures but does not cause them",
          f"It only spins up when the shop floor is hot, and heat also drives the failures. Tools that look "
          f"at correlation flag it; the causal engine conditions on {D.pretty(truth['confounder'])} and finds "
          f"no path to {D.pretty(KPI)}.", tone="bad")

# ================================================================ 3 fix
C.section("How to fix it", "The smallest single setpoint change that halves the failure risk, with its "
          "uncertainty, checked on the plant.", step=3)
rec0 = D.cached_fix(R, 50)
best0 = next((r for r in rec0 if r["fix"]), None)
if best0:
    f0 = best0["fix"]
    with st.spinner("Computing the 90% range from 100 refits…"):
        iv0 = D.cached_interval(R, best0["variable"], f0["pct"])
    verb0 = "Reduce" if f0["pct"] < 0 else "Increase"
    chk0 = next((c for c in rreg["simulator_check"] if c["variable"] == best0["variable"]), None)
    verified = (f" Applied to the simulated plant, it gave a **{100 * chk0['simulated_rel_reduction']:.0f}%** cut."
                if chk0 else "")
    C.callout("Do this", f"{verb0} {D.pretty(best0['variable'])} by {abs(f0['pct']):.1f}%",
              f"{D.pct_label(best0['variable'], f0['pct'])}. Failure risk **{100 * f0['p_fail_before']:.1f}% → "
              f"{100 * f0['p_fail_after']:.1f}%**, a {100 * f0['rel_reduction']:.0f}% cut (90% range "
              f"{100 * iv0['low']:.0f}–{100 * iv0['high']:.0f}%).{verified}", tone="good")
plan0 = D.cached_plan(R, 50)
if not best0:
    C.callout("Verdict", "No single setpoint change is enough", plan0["sentence"],
              tone="warn" if plan0["plan"]["kind"] == "combined" else "bad")
elif plan0["plan"]["gentler"]:
    st.caption(f":material/call_split: {plan0['sentence']}")

ref0 = D.cached_refute(R, best0["variable"]) if best0 else None
if ref0:
    from causaltwin.refute import LABELS
    with st.expander(f"Can we break this recommendation? {ref0['passed']} of {ref0['total']} refutation "
                     f"checks passed", icon=":material/gavel:"):
        st.caption("Each check refits the twin after a deliberate change that would destroy a fake effect. "
                   "A real cause survives all three.")
        C.ledger([("good" if c["passed"] else "bad", LABELS[c["check"]][0], LABELS[c["check"]][1](c),
                   "passed" if c["passed"] else "failed") for c in ref0["checks"]])
        st.caption("These checks catch links that come from trends or chance. They cannot rule out a hidden "
                   "common cause: for that, CausalTwin proposes a switchback experiment (Evidence → Next "
                   "experiment).")

if best0:
    from causaltwin import report
    from causaltwin.refute import LABELS as _RL
    decoy_row = next((r for r in rec0 if r["variable"] == truth["decoy"]), None)
    ctx = {
        "title": f"Simulated machine, {D.REGIME_SHORT[R]}", "data_label": truth["data_label"],
        "period": f"t = {reg['t_start']}–{reg['t_end']}", "risk_pct": 100 * p_base,
        "failures": len(fail_pos), "steps": len(seg), "kpi": KPI,
        "fix": {"variable": best0["variable"], "pct": f0["pct"],
                "label": f"{verb0} {D.pretty(best0['variable'])} by {abs(f0['pct']):.1f}% "
                         f"({D.pct_label(best0['variable'], f0['pct'])})",
                "p_before": f0["p_fail_before"], "p_after": f0["p_fail_after"], "rel": f0["rel_reduction"],
                "interval": (iv0["low"], iv0["high"]),
                "simulated_rel": chk0["simulated_rel_reduction"] if chk0 else None},
        "plan_sentence": plan0["sentence"] if plan0["plan"]["gentler"] else None,
        "causal_paths": [twin.explain(scm, v, KPI) for v in truth["actionable"]],
        "decoy": ({"variable": truth["decoy"], "at_max_pct": decoy_row["max_pct"],
                   "rel_at_max": decoy_row["rel_reduction_at_max_change"]} if decoy_row else None),
        "refutation": {"verdict": ref0["verdict"], "passed": ref0["passed"], "total": ref0["total"],
                       "rows": [(_RL[c["check"]][0], _RL[c["check"]][1](c), c["passed"])
                                for c in ref0["checks"]]},
        "plant_change": ("at t ≈ 2000 the motor-temperature equation stopped fitting (coolant lost half "
                         "its effect); the fix above is re-planned for the new behaviour") if R == 1 else None,
        "last_failure": ex["sentence"] if fail_pos and [i for i in fail_pos if i >= 40] else None,
    }
    st.download_button("Download incident report (.md)", report.incident_markdown(ctx),
                       file_name=f"causaltwin_incident_regime{R + 1}.md", mime="text/markdown",
                       icon=":material/description:", key="incident_report")

alt = [{"option": D.pretty(r["variable"]),
        "smallest change for a 50% cut": D.pct_label(r["variable"], r["fix"]["pct"]) if r["fix"] else "not reachable within ±30%",
        "failure risk after": f"{100 * r['fix']['p_fail_after']:.1f}%" if r["fix"] else "—"}
       for r in rec0]
f1, f2 = st.columns([3, 2], gap="large")
with f1:
    st.markdown("**Other ways to get the same cut**")
    st.dataframe(pd.DataFrame(alt), hide_index=True, width="stretch")
with f2:
    C.callout("Don't do this", f"Don't touch {D.pretty(truth['decoy'])}",
              f"Changing it by 30% changes failure risk by 0%. You would pay for the change and avoid nothing.",
              tone="bad")
    st.page_link("views/simulate.py", label="Try your own change", icon=":material/tune:", width="stretch")

with st.expander("Is it worth it? Enter your costs", icon=":material/payments:"):
    st.caption("The defaults are placeholders to show the calculation, not real figures.")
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
        rows_c.append({"action": f"{D.pretty(r['variable'])} {pct:+.1f}%",
                       "failures avoided": round(avoided, 1),
                       "value of avoided failures": round(avoided * cost_fail),
                       "cost of the change": round(cost),
                       "net": round(avoided * cost_fail - cost)})
    cdf = pd.DataFrame(rows_c).sort_values("net", ascending=False)
    st.dataframe(cdf, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%,d") for c in
                                ["value of avoided failures", "cost of the change", "net"]})
    st.caption("Failures avoided = horizon × (risk before − risk after), from the twin.")
