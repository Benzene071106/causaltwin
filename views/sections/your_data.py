"""Your data & events: run the causal engine on uploaded sensors plus an event log."""
import io
import logging

import pandas as pd
import streamlit as st

from causaltwin import events, pipeline, twin, validate
from ctui import components as C
from ctui import data as D

MAX_ROWS, MAX_COLS = 6000, 16          # the demo machine (3,000 x 13) stays well inside these
# Uploads run causal discovery live on a small free server (0.1 CPU). A dense 6,000 x 16 upload took
# 304 CPU-seconds locally (red-team, 4 Dec), which there would block the app for every visitor for
# most of an hour. 2,000 x 10 took 14 CPU-seconds.
UPLOAD_MAX_ROWS, UPLOAD_MAX_COLS = 2000, 10
DEMO_DIR = D.ROOT / "data" / "events_demo"


def P(c: str) -> str:
    """Readable name; event intensities read as '<type> (event)'."""
    return c[len(events.EVENT_PREFIX):].replace("_", " ") + " (event)" if c.startswith(events.EVENT_PREFIX) \
        else D.pretty(c)


C.page_header("Data", "Your data & events",
              "Sensors are sampled on a clock; events happen at irregular times (maintenance, alarms, shift "
              "changes, failures). CausalTwin aligns both, turns each event type into a fading **event "
              "intensity**, and asks which of them actually drive your KPI.",
              badges=[("Sensors + event log", "accent")])

ev_sum = D.load_json("events.json")["summary"]
s1, s2, s3, s4 = st.columns(4)
with s1:
    C.stat("Maintenance found as a cause", f"{ev_sum['maintenance_found_as_cause']} / {ev_sum['machines']}",
           "demo machines, simulated", tone="good")
with s2:
    C.stat("Fan alarm rejected", f"{ev_sum['fan_alarm_rejected']} / {ev_sum['machines']}",
           f"correlation calls it a cause on {ev_sum['fan_alarm_flagged_by_correlation']}", tone="good")
with s3:
    C.stat("Shift change rejected", f"{ev_sum['shift_change_rejected']} / {ev_sum['machines']}",
           "a distractor event that does nothing")
with s4:
    C.stat("“Maintenance 30% more often”",
           f"{ev_sum['more_maintenance_pred_pct_mean']:.1f}% vs {ev_sum['more_maintenance_real_pct_mean']:.1f}%",
           "twin's predicted cut vs real (simulated)")
st.markdown("")

C.section("1 · Load data", "Sensor CSV: one row per sample, a `timestamp` column and numeric sensors. "
          "Event CSV (optional): `timestamp` and `event` columns. Events named `failure` become the "
          "failure label. Without one, failure = KPI in its worst 10% (you choose whether high or low values are bad).")
src = st.radio("Source", ["Demo machine with an event log (simulated)", "Upload my own CSV files"],
               horizontal=True, key="yd_src")
sensors = evs = None
tidy_notes: list[str] = []
max_rows = MAX_ROWS if src.startswith("Demo") else UPLOAD_MAX_ROWS
if src.startswith("Demo"):
    sensors = pd.read_csv(DEMO_DIR / "sensors.csv")
    evs = pd.read_csv(DEMO_DIR / "events.csv")
    d1, d2 = st.columns(2)
    d1.download_button("Download demo sensors.csv", (DEMO_DIR / "sensors.csv").read_bytes(),
                       "sensors.csv", "text/csv", icon=":material/download:")
    d2.download_button("Download demo events.csv", (DEMO_DIR / "events.csv").read_bytes(),
                       "events.csv", "text/csv", icon=":material/download:")
else:
    u1, u2 = st.columns(2)
    fs = u1.file_uploader("Sensor CSV", type="csv", key="yd_sensors")
    fe = u2.file_uploader("Event CSV (optional)", type="csv", key="yd_events")
    try:
        if fs is not None:
            sensors, tidy_notes = validate.tidy_upload(
                validate.read_csv(fs.getvalue(), "sensor", max_rows=UPLOAD_MAX_ROWS), "sensor")
        if fe is not None:
            evs, ev_notes = validate.tidy_upload(validate.read_csv(fe.getvalue(), "event"), "event",
                                                 event_col="event")
            tidy_notes += ev_notes
    except ValueError as e:
        st.error(str(e))
        st.stop()
    if sensors is None:
        C.empty("Upload a sensor CSV to start, or switch to the demo machine.")
        st.stop()

if len(sensors) > max_rows:
    st.warning(f"Using the first {max_rows:,} rows: causal discovery runs live on a small free server.")
    sensors = sensors.iloc[:max_rows]
half_life = st.slider("Event effect half-life (samples)", 5, 120, 30, 5, key="yd_hl",
                      help="How long an event's influence is assumed to last before fading by half.")
try:
    frame, rep = events.ingest(sensors, evs, half_life=half_life)
    frame, fixes = validate.clean_frame(frame)
except ValueError as e:
    st.error(str(e))
    st.stop()
max_cols = MAX_COLS if src.startswith("Demo") else UPLOAD_MAX_COLS
_inputs = [c for c in frame.columns if c != "failure"]
_cap = max_cols - ("failure" in frame.columns)
if len(_inputs) > _cap:
    keep = st.multiselect(f"{len(_inputs)} columns found; choose up to {_cap} to analyse "
                          "(causal discovery runs live on a small free server)",
                          _inputs, default=_inputs[:_cap], max_selections=_cap, format_func=P,
                          key=f"yd_cols_{abs(hash(tuple(_inputs))) % 10**8}")
    if len(keep) < 2:
        C.empty("Choose at least two columns: a KPI and something that might drive it.")
        st.stop()
    frame = frame[keep + (["failure"] if "failure" in frame.columns else [])]

ec = rep["event_types"]
C.ledger([("", f"{rep['samples']:,} samples × {len(rep['sensors'])} sensors", ", ".join(map(P, rep["sensors"])), "sensors")]
         + [("warn" if t == "failure" else "", f"{n} × {t.replace('_', ' ')}",
             "used as the failure label" if t == "failure" else f"becomes input evt_{t}", "event")
            for t, n in ec.items()]
         + ([("bad", f"{rep['events_outside_range']} events outside the sensor time range", "ignored", "")]
            if rep["events_outside_range"] else [])
         + [("warn", note, "", "") for note in tidy_notes + rep.get("notes", []) + fixes])

C.section("2 · Choose the question")
cols = [c for c in frame.columns if c != "failure"]
# Widget keys carry the column set: when a new file brings different columns, the choices
# start again from sensible defaults instead of keeping the old file's (now invalid) picks.
sig = abs(hash(tuple(cols))) % 10**8
is_demo = src.startswith("Demo")
kpi_default = cols.index("bearing_stress") if "bearing_stress" in cols else len(cols) - 1
c1, c2 = st.columns([1, 2])
kpi = c1.selectbox("KPI (what fails)", cols, index=kpi_default, format_func=P, key=f"yd_kpi_{sig}")
others = [c for c in cols if c != kpi]
lev_default = ([c for c in ("load", "coolant_flow", "spindle_speed", "evt_maintenance", "fan_current") if c in others]
               if is_demo else others[:4])
levers = c2.multiselect("Levers you could change", others, default=lev_default, format_func=P,
                        key=f"yd_levers_{sig}")
exo_default = ([c for c in ("ambient_temp", "load", "coolant_flow", "spindle_speed", "evt_maintenance",
                            "evt_shift_change") if c in others] if is_demo else [])
exo = st.multiselect("Set from outside (nothing in the plant can cause them: setpoints, weather, scheduled events)",
                     others, default=exo_default, format_func=P, key=f"yd_exo_{sig}")
has_failures = "failure" in frame.columns and frame["failure"].nunique() >= 2
kpi_bad = "high"
if not has_failures:
    kpi_bad = st.radio(f"No failure events given. Which values of {P(kpi)} are bad?",
                       ["high", "low"], horizontal=True, key=f"yd_bad_{sig}",
                       format_func=lambda x: {"high": "High is bad (temperature, vibration, stress)",
                                              "low": "Low is bad (yield, oil pressure, efficiency)"}[x],
                       help="Without failure events, a failure is defined as the KPI in its worst 10%. "
                            "Pick the wrong side and every recommendation points the wrong way.")
if not levers:
    C.empty("Pick at least one lever.")
    st.stop()


# Bounded: every distinct upload/choice is one entry, and the server has little memory.
@st.cache_resource(show_spinner="Discovering causes (PCMCI)…", max_entries=8, ttl=3600)
def run(frame_json: str, kpi: str, levers: tuple, exo: tuple, kpi_bad: str = "high"):
    f = pd.read_json(io.StringIO(frame_json), orient="split")
    return pipeline.analyse(f, kpi, list(levers), list(exo) or None, kpi_bad=kpi_bad)


try:
    r = run(frame.to_json(orient="split", double_precision=15), kpi, tuple(levers), tuple(exo), kpi_bad)
except ValueError as e:
    st.error(f"The analysis could not run on this data: {e}")
    st.stop()
except Exception:  # noqa: BLE001 - never show a stack trace for user data; log it instead
    logging.getLogger(__name__).exception("analysis failed on uploaded data")
    st.error("The analysis failed on this data. Check that the columns are numeric sensor readings "
             "sampled over time, then try another KPI or fewer columns.")
    st.stop()

C.section("3 · What drives the KPI, and what only moves with it")
rows = []
for c in others:
    is_cause = c in r["kpi_causes"]
    corr = c in r["correlation_flags"]
    eff = r["scm"] and abs(twin.total_effect(r["scm"], c, kpi)) > 1e-6
    verdict = ("direct cause" if is_cause else "indirect cause" if eff else
               "look-alike: correlated, no causal path" if corr else "no link")
    rows.append({"variable": P(c), "kind": "event" if c.startswith("evt_") else "sensor",
                 "correlation says": "cause" if corr else "—", "CausalTwin says": verdict})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
if r["look_alikes"]:
    C.callout("Don't act on these", ", ".join(P(c) for c in r["look_alikes"]),
              "They move with the KPI, so a dashboard would flag them, but nothing in the discovered graph "
              "connects them to it. Changing them should do nothing.", tone="warn")

_drv = r["failure_driver"]
if _drv and _drv["flagged"]:
    C.callout("Failures follow another sensor", f"{P(_drv['best'])} predicts failures better than {P(kpi)}",
              f"How well each one tells failure steps apart from normal ones (AUC, 0.5 = no better than chance): "
              f"**{P(_drv['best'])} {_drv['best_auc']:.2f}** vs {P(kpi)} {_drv['kpi_auc']:.2f}. The twin models "
              f"failure only through the KPI, so with {P(kpi)} as the KPI it can miss the lever that matters. "
              f"Choose **{P(_drv['best'])}** as the KPI above and compare.", tone="warn")

C.section("4 · Structure checks", "The twin is linear and only sees effects that take at least one sample. "
          "These checks look for the ways that breaks, before you trust any number below.")
_msgs = r["check_messages"]
_warn = [m for m in _msgs if m["tone"] == "warn"]
C.ledger([("good" if r["structure_ok"] else "bad",
           "All checks passed" if r["structure_ok"] else f"{len(_warn)} check(s) failed",
           "No feedback loop, curved effect or same-step link on the levers."
           if r["structure_ok"] else "Treat the recommendation below as unconfirmed until tested on the plant.",
           "passed" if r["structure_ok"] else "failed")]
         + [("warn" if m["tone"] == "warn" else "", P(m["lever"]), m["text"],
             {"feedback": "feedback loop", "curvature": "curved effect", "same_step": "same-step link",
              "hidden_cause": "hidden cause"}[m["check"]]) for m in _msgs])

C.section("5 · Smallest fix")
_kind = r["plan"]["kind"]
if _kind != "single":
    C.callout("Verdict", {"combined": "Change several levers together", "cannot_tell": "Cannot tell from this data",
                          "maintenance": "Call maintenance"}[_kind],
              r["plan_sentence"], tone="warn" if _kind in ("combined", "cannot_tell") else "bad")
elif r["plan"]["gentler"]:
    st.caption(f":material/call_split: {r['plan_sentence']}")
C.callout("Recommendation", r["sentence"],
          (f"Failure label derived from the KPI's {'top' if r['kpi_bad'] == 'high' else 'bottom'} 10% "
           f"({r['kpi_bad']} values are bad, as chosen above), because no failure events were given. "
           if r["failure_derived"] else "") + "A change of an event lever means doing that event more or less "
          "often (e.g. +20% maintenance intensity = maintenance about 20% more often). Moves are capped to the "
          "range each lever covered in the data. SD = the lever's standard deviation as logged: levers are "
          "compared by how many SDs they must move, so the choice of unit cannot change the answer." + ("" if r["structure_ok"] else
          " **A structure check failed (section 4): this number is unconfirmed.**"),
          tone="good" if _kind == "single" and r["structure_ok"] else "warn")
if r["unit_sensitive"]:
    _a, _b = r["unit_sensitive"]["smallest_pct"], r["unit_sensitive"]["smallest_sd"]
    _mv = lambda x: (("Reduce " if x["fix"]["pct"] < 0 else "Increase ") + P(x["variable"]) + " by "
                     + twin.move_text(x["variable"], x["fix"]["pct"], r["units"]))
    C.callout("Depends on your units", f"{_mv(_a)}, or {_mv(_b)}",
              f"Both reach the target. **{P(_a['variable'])}** needs the smallest change in % of its level; "
              f"**{P(_b['variable'])}** needs the smallest change relative to how much it normally varies (SD). "
              "A % of level is only meaningful when the unit's zero is a true zero (kelvin, not °C or °F), "
              "so pick by what each change costs you, not by the smaller number.", tone="warn")
rec_rows = [{"lever": P(x["variable"]),
             "smallest change for a 50% cut": (("−" if x["fix"]["pct"] < 0 else "+") +
                                               twin.move_text(x["variable"], x["fix"]["pct"], r["units"]))
             if x["fix"] else f"not reachable within the allowed {twin.move_text(x['variable'], x['max_pct'], r['units'])}",
             "cut at the largest allowed change": f"{100 * x['rel_reduction_at_max_change']:.0f}%"} for x in r["recommendation"]]
st.dataframe(pd.DataFrame(rec_rows), hide_index=True, width="stretch")
with st.expander("All discovered links"):
    links = [e for e in r["edges"] if not e["self_lag"]]
    if links:
        st.dataframe(pd.DataFrame(links)[["source", "target", "lag", "partial_corr", "p_value"]],
                     hide_index=True, width="stretch")
    else:
        st.caption("No links between different variables passed the significance test.")
if is_demo:
    fc = ", ".join(f"{P(k)} {v}×" for k, v in ev_sum["false_cause_counts"].items())
    st.caption("Demo truth (hidden from the engine): maintenance lowers bearing stress; the fan alarm fires "
               "on high fan current, a symptom of heat; shift changes do nothing. This demo is a typical one "
               f"of 20 simulated machines; across all 20, false causes appeared {fc}.")
