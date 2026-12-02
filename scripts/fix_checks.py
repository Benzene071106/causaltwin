"""Do the new safeguards hold on machines they were not built on?

On 50 fresh simulated machines (seeds 21000-21049, regime 1, 2,000 steps), with the
graph DISCOVERED by PCMCI (not the true graph):

  combined fix   For a 50% target, the gentlest combination of the three setpoints
                 is applied in the simulator with the same noise. Reports predicted vs
                 real cut and the largest single move vs the single-lever fix.
  maintenance    For a 95% target with moves capped at 3%, does the twin say "call
                 maintenance" (it should: no allowed change can get there)?
  refutation     All three real setpoints should survive. As a negative control, the
                 distractor sensor (lube pressure, no effect on the KPI) is forced into
                 the KPI equation on a 300-step window; the placebo should flag it.
ALL DATA SIMULATED. Writes results/fix_checks.json.
"""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from causaltwin import refute, simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

T = simulator.truth_dict()
V, K, U, ACT = T["variables"], T["kpi"], T["units"], T["actionable"]
NOT_ACT = [v for v in V if v not in ACT]
SEEDS = list(range(21000, 21050))


def machine(seed: int) -> dict:
    r = simulator.BASE_EDGES
    cfg = simulator.SimConfig(seed=seed, T=2000, regime_change_t=2000, regimes=[r, r])
    df = simulator.simulate(cfg)
    res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=T["exogenous"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(df[V], edges)
    fm = twin.fit_failure(df[K], df["failure"])

    rec = twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.5)
    combos = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.5, max_size=3)
    plan = twin.fix_plan(rec, combos, scm, K, NOT_ACT)
    out = {"seed": seed, "plan_kind": plan["kind"]}
    g = plan.get("gentler")
    if g:
        f = g["fix"]
        sim = simulator.simulate(cfg, shift={v: twin.to_model_delta(v, p, U) for v, p in f["moves"].items()})
        p0, p1 = df["fail_prob"].iloc[50:].mean(), sim["fail_prob"].iloc[50:].mean()
        out["combined"] = {"levers": g["levers"], "pct_each": f["pct_each"],
                           "single_pct": abs(plan["single"]["fix"]["pct"]),
                           "predicted": f["rel_reduction"], "real": float((p0 - p1) / p0)}

    rec95 = twin.smallest_fix(scm, fm, df[K], K, ACT, U, 0.95, max_pct=3.0)
    com95 = twin.combined_fix(scm, fm, df[K], K, ACT, U, 0.95, max_pct=3.0, max_size=3)
    out["maintenance_called"] = twin.fix_plan(rec95, com95, scm, K, NOT_ACT)["kind"] == "maintenance"

    out["real_levers_survived"] = sum(refute.refute(df[V], edges, v, K, seed=seed)["verdict"] == "survived"
                                      for v in ACT)
    bad = [e for e in edges if e[1] != K] + [(p, K, 1) for p in ("vibration", "motor_temp", "lube_pressure")]
    fl = refute.refute(df[V].iloc[:300], bad, "lube_pressure", K, seed=seed)
    out["fluke_flagged"] = fl["verdict"] == "questionable"
    out["fluke_placebo_failed"] = not fl["checks"][0]["passed"]
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=-1)(delayed(machine)(s) for s in SEEDS)
    c = [r["combined"] for r in rows if "combined" in r]
    err = np.array([abs(x["predicted"] - x["real"]) for x in c])
    summary = {
        "machines": len(rows),
        "gentler_combination_found": len(c),
        "combined_largest_move_pct_mean": round(float(np.mean([x["pct_each"] for x in c])), 1),
        "single_fix_pct_mean": round(float(np.mean([x["single_pct"] for x in c])), 1),
        "combined_real_cut_pct_mean": round(100 * float(np.mean([x["real"] for x in c])), 1),
        "combined_predicted_cut_pct_mean": round(100 * float(np.mean([x["predicted"] for x in c])), 1),
        "combined_abs_error_pts_mean": round(100 * float(err.mean()), 1),
        "combined_abs_error_pts_max": round(100 * float(err.max()), 1),
        "maintenance_called_when_unreachable": sum(r["maintenance_called"] for r in rows),
        "real_levers_survived": [sum(r["real_levers_survived"] for r in rows), 3 * len(rows)],
        "fluke_link_flagged": sum(r["fluke_flagged"] for r in rows),
        "fluke_link_placebo_failed": sum(r["fluke_placebo_failed"] for r in rows),
    }
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "seeds": [SEEDS[0], SEEDS[-1]],
           "runtime_s": round(time.perf_counter() - t0, 1), "summary": summary, "machines": rows}
    (ROOT / "results" / "fix_checks.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
