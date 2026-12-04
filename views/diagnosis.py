"""Diagnosis: the main page and the twin's command view. What is going wrong, why, and the
smallest change that fixes it. Everything is computed live by the fitted causal twin or
read from results/; nothing on this page is a placeholder."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin import twin
from ctui import components as C
from ctui import data as D
from ctui import insight as I
from ctui import theme

df, truth, disc, dyn, recj = D.load()
KPI, UNITS = truth["kpi"], truth["units"]
CANDIDATES = D.candidates()
R = D.regime()
scm, fm, seg = D.fitted_twin(R)
rreg = recj["regimes"][R]
reg = truth["regimes"][R]
DECOY = truth["decoy"]

C.page_header(
    "Diagnosis · live twin", "Machine diagnosis",
    "What is going wrong, **why** it is happening, and the **smallest change that fixes it**. "
    "Computed live by the causal twin from the machine's sensor data.",
    badges=[(D.REGIME_SHORT[R], "accent"), ("Simulated machine", "")])

# ================================================================ shared numbers
p_base = D.baseline_risk(R)
fails = seg["failure"].to_numpy()
fail_pos = [i for i, f in enumerate(fails) if f == 1]
rate = len(fail_pos) / len(seg)
fp = seg["fail_prob"].to_numpy()
recent, earlier = float(fp[-200:].mean()), float(fp[:-200].mean())
trend = (recent - earlier) / earlier if earlier else 0.0
rec0 = D.cached_fix(R, 50)
best0 = next((r for r in rec0 if r["fix"]), None)
chk0 = next((c for c in rreg["simulator_check"] if best0 and c["variable"] == best0["variable"]), None)

# ================================================================ 1 problem
C.section("The problem", f"A failure here is a simulated overload event: at every step the bearing overloads "
          f"with a chance set by {D.pretty(KPI)}, drawn independently each step. The simulated machine does not "
          "stop, so events can come back to back.", step=1)
a1, a2 = st.columns([1.1, 2], gap="medium")
with a1:
    C.health(1 - rate, f"{100 * (1 - rate):.0f}%", "failure-free steps",
             theme.GOOD if rate < 0.05 else (theme.WARN if rate < 0.15 else theme.BAD),
             [("Risk per step", f"{100 * p_base:.1f}%"),
              ("Failures", f"{len(fail_pos):,} / {len(seg):,}"),
              ("Last failure", f"t={reg['t_start'] + fail_pos[-1]}" if fail_pos else "none"),
              ("Trend, last 200", f"{100 * trend:+.0f}%")],
             "Machine health", C.badge("rising" if trend > 0.1 else ("falling" if trend < -0.1 else "steady"),
                                       "bad" if trend > 0.1 else ("good" if trend < -0.1 else "")))
with a2:
    roll = df["fail_prob"].rolling(200, min_periods=1).mean()
    xs = roll.index[::4]
    fig = go.Figure()
    fig.add_vrect(x0=reg["t_start"], x1=reg["t_end"], fillcolor=theme.rgba(theme.ACCENT, 0.06), line_width=0,
                  layer="below")
    fig.add_trace(go.Scatter(x=xs, y=100 * roll.values[::4], mode="lines", name="failure risk (200-step avg)",
                             line=dict(color=theme.ACCENT, width=2, shape="spline", smoothing=0.6),
                             fill="tozeroy", fillcolor=theme.rgba(theme.ACCENT, 0.10),
                             hovertemplate="t = %{x}<br>risk %{y:.1f}%<extra></extra>"))
    ft = df.index[df["failure"] == 1]
    fig.add_trace(go.Scatter(x=ft, y=np.full(len(ft), -1.6), mode="markers", name="failure event",
                             marker=dict(symbol="line-ns-open", size=6, color=theme.rgba(theme.BAD, 0.4),
                                         line=dict(width=1)),
                             hovertemplate="failure at t = %{x}<extra></extra>"))
    fig.add_vline(x=truth["regime_change_t"], line_dash="dot", line_color=theme.WARN,
                  annotation_text="coolant degrades", annotation_position="top right",
                  annotation_font_color=theme.WARN)
    fig.add_annotation(x=(reg["t_start"] + reg["t_end"]) / 2, y=1.0, yref="paper", text="PERIOD DIAGNOSED",
                       showarrow=False, font=dict(family=theme.MONO, size=10, color=theme.ACCENT_SOFT),
                       yanchor="bottom")
    fig.update_layout(title="Failure risk over time", hovermode="x unified", showlegend=True,
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom",
                                  yref="paper", font=dict(size=11)),
                      yaxis=dict(title="risk per step (%)", rangemode="tozero", ticksuffix="%"),
                      xaxis=dict(title="time step", showspikes=True, spikecolor=theme.TEXT_FAINT,
                                 spikethickness=1, spikedash="dot"),
                      margin=dict(t=58))
    C.chart(fig, height=300)

# alerts and recent events, from the twin's own monitors and the data
alerts = []
if R == 1:
    SF = D.load_json("stale_fix.json")["summary"]
    alerts.append(("warn", "Plant change detected near t = 2000",
                   f"The motor-temperature equation stopped fitting: the coolant lost half its effect. "
                   f"Named correctly on {SF['equation_blamed'].get('motor_temp', 0)} of "
                   f"{SF['changing_machines']} simulated test runs. The fix below is re-planned.", "alarm"))
alerts.append(("bad" if rate >= 0.05 else "warn", f"{100 * rate:.1f}% of steps end in a failure",
               f"Average failure risk {100 * p_base:.1f}% per step in t = {reg['t_start']}–{reg['t_end']}.",
               "risk"))
alerts.append(("warn", f"{D.pretty(DECOY)} looks guilty but is not",
               "It rises with failures, yet the causal engine finds no path from it to the failure. "
               "Acting on it would change nothing.", "symptom"))
if best0 and chk0:
    alerts.append(("good", "Recommended fix checked on the simulated plant",
                   f"Twin predicted a {100 * chk0['predicted_rel_reduction']:.0f}% cut; the simulated plant "
                   f"gave {100 * chk0['simulated_rel_reduction']:.0f}%.", "check"))
events = []
for i in fail_pos[::-1][:5]:
    t_abs = reg["t_start"] + i
    events.append(("bad", f"Failure at t = {t_abs}",
                   f"{D.pretty(KPI)} {float(I.physical(KPI, seg[KPI].iloc[i])):.1f} · "
                   f"overload chance at that step {100 * float(fp[i]):.1f}%", f"−{len(seg) - 1 - i} steps"))
b1, b2 = st.columns(2, gap="medium")
with b1:
    C.card("Alerts", C.feed(alerts), C.badge(f"{len(alerts)} active", "warn"))
with b2:
    C.card("Recent failure events", C.feed(events) if events else "<div class='ct-empty'>No failures</div>",
           C.badge("latest first"))

# ---- the machine itself: recorded state at any step, the fix replayed on it, and a stale-fix warning
C.section("Machine view", "The spindle as it was at the chosen step. Tags show the readings recorded at that step; sensors with no "
          "causal path to the failure are dimmed. Switch on the fix to replay the same moment with the recommended "
          "change applied for the 60 steps before it: the green pulse is the causal path the fix travels.")
k1, k2 = st.columns([3, 1.2], vertical_alignment="bottom")
default_pos = fail_pos[-1] if fail_pos else len(seg) - 1
t_pick = k1.slider("Time step", reg["t_start"] + 60, reg["t_end"] - 1, reg["t_start"] + max(60, default_pos),
                   key=f"plant_t_{R}", help="Defaults to the most recent failure.")
show_fix = k2.toggle("Replay with the recommended fix", value=True, key="plant_fix")
pv = I.plant_view(R, t_pick - reg["t_start"], show_fix)
sf = I.stale_fix(R)
stale = (f"Plant changed: the healthy-regime fix ({D.pretty(sf['variable'])} {sf['pct']:+.1f}%) promised a "
         f"{100 * sf['promised']:.0f}% cut, on today's twin it gives {100 * sf['now']:.0f}%. Re-planned fix shown."
         if sf else None)
from ctui import plant as P  # noqa: E402
fx = pv["fix"]
C._html(P.schematic(pv["state"], pv["roles"], pv["risk"], t_pick, pv["failed"], on_path=pv["on_path"],
                    fix_state=fx["state"] if fx else None, fix_risk=fx["risk"] if fx else None,
                    fix_path=fx["path"] if fx else None, stale=stale))
if fx:
    st.caption(f"Fix replayed: {D.pretty(fx['variable'])} {fx['pct']:+.1f}% from t = {max(reg['t_start'], t_pick - 60)}. "
               f"Same recorded noise, twin's equations (counterfactual replay). Risk at this step "
               f"{100 * pv['risk']:.1f}% → {100 * fx['risk']:.1f}%.")

# ================================================================ 2 why
C.section("Why it is happening", "The causes the engine found in the data, and how strongly each setpoint "
          "pushes the failure risk. A setpoint can only matter if a causal path runs from it to "
          f"{D.pretty(KPI)}.", step=2)
w1, w2 = st.columns([1.15, 1], gap="medium")
with w1:
    rows = []
    for v in CANDIDATES:
        wi = twin.what_if(scm, fm, seg[KPI], KPI, {v: twin.to_model_delta(v, 10.0, UNITS)})
        rows.append((D.pretty(v) + (" · not a cause" if v == DECOY else ""), -100 * wi["abs_reduction"]))
    rows.sort(key=lambda x: abs(x[1]))
    vals = [r[1] for r in rows]
    fig = go.Figure(go.Bar(
        x=vals, y=[r[0] for r in rows], orientation="h",
        marker_color=[theme.UP if v > 0.05 else (theme.DOWN if v < -0.05 else theme.BASELINE) for v in vals],
        text=[f"{v:+.1f} pts" for v in vals], textposition="outside", cliponaxis=False,
        textfont=dict(family=theme.MONO, size=11, color=theme.TEXT_MUTED),
        hovertemplate="%{y}<br>raise 10% → risk %{x:+.2f} pts<extra></extra>"))
    fig.add_vline(x=0, line_color=theme.BORDER, line_width=1)
    lim = max(abs(v) for v in vals) * 1.35 or 1
    fig.update_layout(title="If each setpoint were raised 10%: change in failure risk",
                      xaxis=dict(title="percentage points  ·  orange raises risk, blue lowers it",
                                 range=[-lim, lim], zeroline=False),
                      yaxis=dict(title=None), bargap=0.5)
    C.chart(fig, height=300)
with w2:
    paths = I.ranked_paths(R)
    mx = max((abs(p["effect"]) for p in paths), default=1)
    body = "".join(C.path_row(p["nodes"], KPI, p["effect"], mx) for p in paths[:5])
    C.card("Ranked causal paths to the failure", body or "<div class='ct-empty'>No causal path found</div>",
           C.badge("strength = effect along the path"))
if fail_pos:
    last = [i for i in fail_pos if i >= 40]
    if last:
        with st.spinner("Explaining the most recent failure…"):
            ex = D.explain_one(R, last[-1])
        C.callout(f"Most recent failure, t = {ex['t_abs']}", "What caused it", ex["sentence"])
C.callout("Not a cause", f"{D.pretty(DECOY)} rises with failures but does not cause them",
          f"It only spins up when the shop floor is hot, and heat also drives the failures. Tools that look "
          f"at correlation flag it; the causal engine conditions on {D.pretty(truth['confounder'])} and finds "
          f"no path to {D.pretty(KPI)}.", tone="bad")

# ================================================================ 3 fix
C.section("How to fix it", "The smallest single setpoint change that halves the failure risk, with its "
          "uncertainty, checked on the plant.", step=3)
f1, f2 = st.columns([1.25, 1], gap="medium")
with f1:
    if best0:
        f0 = best0["fix"]
        with st.spinner("Computing the 90% range from 100 refits…"):
            iv0 = D.cached_interval(R, best0["variable"], f0["pct"])
        verb0 = "Reduce" if f0["pct"] < 0 else "Increase"
        verified = (f" Applied to the simulated plant, it gave a **{100 * chk0['simulated_rel_reduction']:.0f}%** cut."
                    if chk0 else "")
        rel = 100 * f0["rel_reduction"]
        C.fix_card("Do this", f"{verb0} {D.pretty(best0['variable'])} by {abs(f0['pct']):.1f}%",
                   f"{D.pct_label(best0['variable'], f0['pct'])}. Failure risk **{100 * f0['p_fail_before']:.1f}% → "
                   f"{100 * f0['p_fail_after']:.1f}%**, a {rel:.0f}% cut (90% range "
                   f"{100 * iv0['low']:.0f}–{100 * iv0['high']:.0f}%).{verified}",
                   f"{100 * f0['p_fail_before']:.1f}%", f"{100 * f0['p_fail_after']:.1f}%", f"−{rel:.0f}%",
                   "<div style='font-size:0.75rem;color:#9BA3B4;margin-bottom:0.1rem'>Cut in failure risk: "
                   "estimate, 90% range from 100 refits, and the 50% target (dashed)</div>"
                   + C.range_bar(100 * iv0["low"], rel, 100 * iv0["high"], 100, target=50))
        with st.spinner("Checking the fix against 100 refits and the logged data…"):
            fc = I.fix_checks(R)
        rows = []
        rbf = fc["robust"]
        if rbf:
            rows.append(("good" if rbf["cvar10"] >= 0.5 else "warn", "Safe version",
                         f"{'Reduce' if rbf['pct'] < 0 else 'Increase'} {D.pretty(rbf['variable'])} by "
                         f"{abs(rbf['pct']):.1f}%: even the worst 10% of {rbf['n']} refitted twins get a "
                         f"{100 * rbf['cvar10']:.0f}% cut (average {100 * rbf['mean']:.0f}%).",
                         f"{rbf['pct']:+.1f}%"))
        sc = D.cached_checks(R)
        lev = best0["variable"]
        fl = sc["flags"].get(lev, [])
        rv = sc["levers"][lev]["robustness"]
        if fl:
            rows.append(("bad", "Structure checks",
                         f"The 90% range is not reliable: {', '.join(f.replace('_', '-') for f in fl)} found on "
                         f"{D.pretty(lev)}. The range only covers noise in the data, not a wrong structure.",
                         "failed"))
        else:
            rows.append(("good", "Structure checks",
                         "No feedback loop, curved effect or same-step link found, so the 90% range "
                         "(which covers noise in the data, not a wrong structure) can be read as is."
                         + (f" A hidden cause would have to explain {100 * rv:.0f}% of the leftover variation "
                            "on the weakest link of this path to erase it; logs cannot rule that out."
                            if rv is not None else ""), "passed"))
        if fc["log"]:
            vd = fc["log"]["verdict"]
            rows.append(({"verified": "good", "logs disagree": "bad"}.get(vd, "warn"), "Checked on logged data",
                         fc["log"]["sentence"], vd))
        if rows:
            C.ledger(rows)
    else:
        C.empty("No single setpoint reaches a 50% cut within ±30% in this period.")
with f2:
    opts = [r for r in rec0]
    names = [D.pretty(r["variable"]) for r in opts]
    before = [100 * (r["fix"]["p_fail_before"] if r["fix"] else p_base) for r in opts]
    after = [100 * r["fix"]["p_fail_after"] if r["fix"] else None for r in opts]
    fig = go.Figure()
    for n, b, a, r in zip(names, before, after, opts):
        if a is not None:
            fig.add_trace(go.Scatter(x=[b, a], y=[n, n], mode="lines", line=dict(color=theme.BORDER, width=6),
                                     showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=before, y=names, mode="markers", name="risk now",
                             marker=dict(color=theme.BAD, size=11, line=dict(color=theme.CARD, width=2)),
                             hovertemplate="%{y}: now %{x:.1f}%<extra></extra>"))
    ok = [(n, a, r) for n, a, r in zip(names, after, opts) if a is not None]
    fig.add_trace(go.Scatter(x=[a for _, a, _ in ok], y=[n for n, _, _ in ok], mode="markers+text",
                             name="after the smallest fix", text=[D.pct_label(r["variable"], r["fix"]["pct"]).split(" (")[0]
                                                                   for _, _, r in ok],
                             textposition="middle left", textfont=dict(family=theme.MONO, size=10.5,
                                                                       color=theme.TEXT_MUTED),
                             marker=dict(color=theme.GOOD, size=11, line=dict(color=theme.CARD, width=2)),
                             hovertemplate="%{y}: after %{x:.1f}%<extra></extra>"))
    nok = [n for n, a in zip(names, after) if a is None]
    if nok:
        fig.add_trace(go.Scatter(x=[p_base * 100] * len(nok), y=nok, mode="markers", name="cannot reach 50%",
                                 marker=dict(color=theme.BASELINE, size=11, symbol="x-thin-open", line=dict(width=2)),
                                 hovertemplate="%{y}: no change within ±30% halves the risk<extra></extra>"))
    fig.update_layout(title="Every lever: risk now → after its smallest 50% fix",
                      xaxis=dict(title="failure risk per step (%)", rangemode="tozero", ticksuffix="%"),
                      yaxis=dict(title=None, autorange="reversed"))
    C.chart(fig, height=290, legend_bottom=True)

# ---- verdict when one setpoint is not enough, refutation checks, incident report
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
                "label": f"{verb0} {D.pretty(best0['variable'])}: {D.pct_label(best0['variable'], f0['pct'])}",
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
g1, g2 = st.columns([1.25, 1], gap="medium")
with g1:
    with st.expander("Other ways to get the same cut", icon=":material/table_rows:", expanded=False):
        st.dataframe(pd.DataFrame(alt), hide_index=True, width="stretch")
with g2:
    C.callout("Don't do this", f"Don't touch {D.pretty(DECOY)}",
              "Changing it by 30% changes failure risk by 0%. You would pay for the change and avoid nothing.",
              tone="bad")
    st.page_link("views/simulate.py", label="Open the intervention advisor", icon=":material/tune:",
                 width="stretch")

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
