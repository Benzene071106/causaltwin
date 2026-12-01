"""Stress round 3: push the three newest claims outside the conditions they were
measured in. ALL DATA SIMULATED. Seeds are new (never used by the main runs).

  A. Head-to-head (100 machines per variant): 500 steps of data; double sensor noise;
     5% and 20% change size; a NON-LINEAR plant (causes of the KPI act through a
     saturating curve, so the linear twin's assumption is broken).
  B. Decision-focused experiments (50 fresh machines): prior uncertainty 25% and 100%
     instead of the 50% fixed in advance, plus 50% on new seeds.
  C. Plant-change alarm (100 changing + 100 unchanged fresh machines per variant):
     a change half as large; a change at t = 3000 (3,000 monitored steps, threshold
     still set on 2,000); the original change on new seeds.
Writes results/stress_round3.json."""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from joblib import Parallel, delayed  # noqa: E402

import experiment_curve as ec  # noqa: E402
import head_to_head as hh  # noqa: E402
import stale_fix as sf  # noqa: E402
from causaltwin import simulator  # noqa: E402


def r2_half():
    e = dict(simulator.BASE_EDGES)
    e[("coolant_flow", "motor_temp", 1)] = -0.45
    e[("spindle_speed", "motor_temp", 1)] = 0.20
    return e


def part_a():
    seeds = range(7000, 7100)
    variants = {"500 steps": dict(n=500), "double noise": dict(noise=2.0),
                "5% change": dict(pct=5.0), "20% change": dict(pct=20.0),
                "non-linear plant": dict(nonlinear=True)}
    out = {}
    for name, kw in variants.items():
        eps = Parallel(n_jobs=-1)(delayed(hh.episode)(s, 1, (), **kw) for s in seeds)
        out[name] = hh.summarise(eps)
        r = out[name]
        print("A", name, {m: (r[m]["mean_real_cut_pct"], r[m].get("matched_oracle"),
                              r[m]["worse_than_doing_nothing"]) for m in hh.METHODS},
              "pred err", r["causaltwin_prediction_abs_error_pts_mean"], flush=True)
    return out


def part_b():
    out = {}
    for name, (seeds, prior) in {"prior 25%": (ec.SEEDS, 0.25), "prior 100%": (ec.SEEDS, 1.0),
                                 "prior 50%, new seeds": (range(2100, 2150), 0.5)}.items():
        ms = Parallel(n_jobs=-1)(delayed(ec.machine)(s, prior) for s in seeds)
        out[name] = ec.summarise(ms)
        g = out[name]["mean_gap_to_target_pts_by_round"]
        print("B", name, {p: (v[2], v[5], v[10]) for p, v in g.items()},
              {k: v for k, v in out[name].items() if k.startswith("decision_focused_vs")}, flush=True)
    return out


def part_c():
    cal = Parallel(n_jobs=-1)(delayed(sf.calib)(s) for s in range(4000, 4050))
    thr, kthr = max(c[0] for c in cal), max(c[1] for c in cal)
    out = {"threshold_twin": thr}
    for name, (change, r2, ch_seeds, nc_seeds) in {
            "half-size change": (2000, r2_half(), range(8000, 8100), range(8500, 8600)),
            "change at t=3000": (3000, sf.R2, range(8100, 8200), range(8600, 8700)),
            "original change, new seeds": (2000, sf.R2, range(8200, 8300), range(8700, 8800))}.items():
        jobs = [(s, True) for s in ch_seeds] + [(s, False) for s in nc_seeds]
        res = Parallel(n_jobs=-1)(delayed(sf.evaluate)(s, c, thr, kthr, change, r2) for s, c in jobs)
        ch = [r for r in res if r["changes"]]
        nc = [r for r in res if not r["changes"]]
        caught = [r["alarm_t"] - change for r in ch if r["alarm_t"] is not None and r["alarm_t"] >= change]
        kcaught = [r for r in ch if r["kpi_alarm_t"] is not None and r["kpi_alarm_t"] >= change]
        eq = {}
        for r in ch:
            if r["alarm_t"] is not None and r["alarm_t"] >= change:
                eq[r["alarm_equation"]] = eq.get(r["alarm_equation"], 0) + 1
        opts = [o for r in ch for o in r.get("old_options", [])]
        cool = [o for o in opts if o["variable"] == "coolant_flow"]
        out[name] = {
            "caught": len(caught), "of": len(ch),
            "false_alarm_before_change": sum(r["alarm_t"] is not None and r["alarm_t"] < change for r in ch),
            "false_alarm_unchanged": sum(r["alarm_t"] is not None for r in nc), "unchanged": len(nc),
            "delay_median": float(sorted(caught)[len(caught) // 2]) if caught else None,
            "kpi_monitor_caught": len(kcaught), "equation_blamed": eq,
            "coolant_option_real_cut_pct": round(100 * sum(o["real_cut_after_change"] for o in cool) / len(cool), 1) if cool else None,
            "coolant_option_new_twin_pct": round(100 * sum(o["new_twin_predicted"] for o in cool) / len(cool), 1) if cool else None,
            "coolant_option_old_twin_pct": round(100 * sum(o["old_twin_predicted"] for o in cool) / len(cool), 1) if cool else None,
        }
        print("C", name, out[name], flush=True)
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    parts = sys.argv[1] if len(sys.argv) > 1 else "abc"
    path = ROOT / "results" / "stress_round3.json"
    out = json.loads(path.read_text()) if path.exists() else {"data": "SIMULATED"}
    out["protocol"] = __doc__.strip()
    if "a" in parts:
        out["head_to_head"] = part_a()
    if "b" in parts:
        out["experiments"] = part_b()
    if "c" in parts:
        out["alarm"] = part_c()
    out["runtime_s_last"] = round(time.perf_counter() - t0, 1)
    path.write_text(json.dumps(out, indent=2, default=float))
    print("runtime", out["runtime_s_last"])
