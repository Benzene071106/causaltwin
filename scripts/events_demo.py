"""Event data demo and check (SIMULATED). Writes the demo upload files
data/events_demo/{sensors.csv,events.csv,truth.json} and results/events.json.

Question: given sensors plus an event log (maintenance, alarms, shift changes,
failures), does CausalTwin find that maintenance is a real cause, that the fan alarm
is a symptom, and that shift changes do nothing? Does its prediction for "maintenance
30% more often" match the simulated plant? Checked on the demo machine and 20 more
machines (seeds 11-30)."""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from causaltwin import events, pipeline  # noqa: E402

KPI = "bearing_stress"
LEVERS = ["load", "coolant_flow", "spindle_speed", "evt_maintenance", "fan_current"]
EXO = ["ambient_temp", "load", "coolant_flow", "spindle_speed", "evt_maintenance", "evt_shift_change"]
MORE = 1.3   # maintenance 30% more often
DEMO_SEED = 13  # a typical machine of the 20 (17 of 20 have no false cause); the spread is reported


def one(seed):
    s, e, t = events.generate(seed)
    f, rep = events.ingest(s, e)
    r = pipeline.analyse(f, KPI, LEVERS, EXO)
    rec = {x["variable"]: x for x in r["recommendation"]}
    # twin's prediction for +30% maintenance intensity (= 30% more frequent)
    from causaltwin import twin
    d = twin.to_model_delta("evt_maintenance", 100 * (MORE - 1), r["units"])
    pred = twin.what_if(r["scm"], r["fm"], f[KPI], KPI, {"evt_maintenance": d})["rel_reduction"]
    _, _, t2 = events.generate(seed, maint_scale=MORE)
    real = (t["fail_prob_mean"] - t2["fail_prob_mean"]) / t["fail_prob_mean"]
    best = next((x for x in r["recommendation"] if x["fix"]), None)
    return {"seed": seed, "events": rep["event_types"], "kpi_causes": r["kpi_causes"],
            "correlation_flags": r["correlation_flags"], "look_alikes": r["look_alikes"],
            "maintenance_found": "evt_maintenance" in r["kpi_causes"],
            "maintenance_effect": r["total_effects"]["evt_maintenance"],
            "alarm_rejected": "evt_fan_alarm" not in r["kpi_causes"],
            "alarm_flagged_by_correlation": "evt_fan_alarm" in r["correlation_flags"],
            "shift_rejected": "evt_shift_change" not in r["kpi_causes"],
            "more_maintenance_predicted": pred, "more_maintenance_real": real,
            "best_fix": {"variable": best["variable"], "pct": best["fix"]["pct"]} if best else None,
            "sentence": r["sentence"]}


if __name__ == "__main__":
    out_dir = ROOT / "data" / "events_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    s, e, t = events.generate(DEMO_SEED)
    s.to_csv(out_dir / "sensors.csv", index=False, float_format="%.4f")
    e.to_csv(out_dir / "events.csv", index=False)
    (out_dir / "truth.json").write_text(json.dumps(t, indent=2))
    runs = Parallel(n_jobs=-1)(delayed(one)(sd) for sd in range(11, 31))
    err = [abs(r["more_maintenance_predicted"] - r["more_maintenance_real"]) for r in runs]
    summary = {"machines": len(runs),
               "maintenance_found_as_cause": sum(r["maintenance_found"] for r in runs),
               "maintenance_effect_negative": sum(r["maintenance_effect"] < 0 for r in runs),
               "fan_alarm_rejected": sum(r["alarm_rejected"] for r in runs),
               "fan_alarm_flagged_by_correlation": sum(r["alarm_flagged_by_correlation"] for r in runs),
               "shift_change_rejected": sum(r["shift_rejected"] for r in runs),
               "more_maintenance_pred_pct_mean": round(100 * float(np.mean([r["more_maintenance_predicted"] for r in runs])), 1),
               "more_maintenance_real_pct_mean": round(100 * float(np.mean([r["more_maintenance_real"] for r in runs])), 1),
               "more_maintenance_abs_err_pts_mean": round(100 * float(np.mean(err)), 1),
               "more_maintenance_abs_err_pts_max": round(100 * float(np.max(err)), 1),
               "false_causes_seen": sorted({c for r in runs for c in r["kpi_causes"]
                                            if c not in ("motor_temp", "vibration", "evt_maintenance")})}
    summary["false_cause_counts"] = {c: sum(c in r["kpi_causes"] for r in runs) for c in summary["false_causes_seen"]}
    demo = next(r for r in runs if r["seed"] == DEMO_SEED)
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "summary": summary, "demo": demo, "runs": runs}
    (ROOT / "results" / "events.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2)); print(demo["sentence"])
