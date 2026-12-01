"""Stress test the method, not just the app: many random seeds, shorter data and
noisier sensors. Is the decoy still rejected? Are the true causes still found?
Does the recommended fix still work when re-run in the simulator?
All data SIMULATED. Writes results/stress_method.json."""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from causaltwin import simulator, twin  # noqa: E402
from causaltwin.baselines import lagged_correlation_parents  # noqa: E402
from causaltwin.discovery import edge_set, parents_of, run_pcmci, score  # noqa: E402

truth = simulator.truth_dict()
V, kpi, decoy, units = truth["variables"], truth["kpi"], truth["decoy"], truth["units"]
true_r1 = {(e["source"], e["target"], e["lag"]) for e in truth["regimes"][0]["edges"] if not e["self_lag"]}
cands = truth["actionable"] + [decoy]


def one_run(seed, n, noise_sd):
    cfg = simulator.SimConfig(seed=seed, T=n + 200, regime_change_t=n, noise_sd=noise_sd)
    df = simulator.simulate(cfg)
    seg = df.iloc[:n]
    res = run_pcmci(seg[V], tau_max=3, alpha=0.01, exogenous=truth["exogenous"])
    s = score(edge_set(res["edges"]), true_r1)
    par = parents_of(res["edges"], kpi)
    corr = lagged_correlation_parents(seg[V], kpi)
    out = {"seed": seed, "n": n, "noise_sd": noise_sd, "precision": s["precision"],
           "recall": s["recall"], "decoy_rejected": decoy not in par,
           "true_causes_found": set(truth["true_causes_of_kpi"]) <= set(par),
           "corr_flags_decoy": bool(corr.loc[corr.source == decoy, "flagged"].iloc[0])}
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(seg[V], edges)
    if seg["failure"].sum() < 5:
        out["fix_check"] = None
        return out
    fm = twin.fit_failure(seg[kpi], seg["failure"])
    rec = twin.smallest_fix(scm, fm, seg[kpi], kpi, cands, units)
    best = next((r for r in rec if r["fix"]), None)
    if best:
        d = twin.to_model_delta(best["variable"], best["fix"]["pct"], units)
        sim = simulator.simulate(cfg, shift={best["variable"]: d})
        w = slice(50, n)
        p0, p1 = df["fail_prob"].iloc[w].mean(), sim["fail_prob"].iloc[w].mean()
        iv = twin.effect_interval(seg[V + ["failure"]], edges, kpi, {best["variable"]: d},
                                  B=100, block=min(50, n // 10))
        sim_rr = float((p0 - p1) / p0)
        out["fix_check"] = {"variable": best["variable"], "pct": best["fix"]["pct"],
                            "predicted": best["fix"]["rel_reduction"],
                            "interval_90": [iv["low"], iv["high"]],
                            "simulated": sim_rr,
                            "inside_interval": bool(iv["low"] - 1e-3 <= sim_rr <= iv["high"] + 1e-3)}
        out["decoy_effect"] = abs(twin.total_effect(scm, decoy, kpi))
    return out


t0 = time.perf_counter()
runs = []
grid = [(s, 2000, 1.0) for s in range(1, 21)] + [(s, 500, 1.0) for s in range(1, 11)] \
     + [(s, 300, 1.0) for s in range(1, 11)] + [(s, 2000, 2.0) for s in range(1, 11)]
for seed, n, sd in grid:
    runs.append(one_run(seed, n, sd))


def summarise(rs):
    fx = [r["fix_check"] for r in rs if r.get("fix_check")]
    err = [abs(f["predicted"] - f["simulated"]) for f in fx]
    return {"runs": len(rs),
            "decoy_rejected": sum(r["decoy_rejected"] for r in rs),
            "true_causes_found": sum(r["true_causes_found"] for r in rs),
            "corr_flags_decoy": sum(r["corr_flags_decoy"] for r in rs),
            "precision_mean": round(float(np.mean([r["precision"] for r in rs])), 3),
            "precision_min": round(float(np.min([r["precision"] for r in rs])), 3),
            "recall_mean": round(float(np.mean([r["recall"] for r in rs])), 3),
            "recall_min": round(float(np.min([r["recall"] for r in rs])), 3),
            "fix_checked": len(fx),
            "simulated_inside_90pct_range": sum(f["inside_interval"] for f in fx),
            "fix_abs_error_pts_mean": round(100 * float(np.mean(err)), 2) if err else None,
            "fix_abs_error_pts_max": round(100 * float(np.max(err)), 2) if err else None,
            "decoy_effect_max": round(float(max(r.get("decoy_effect", 0) for r in rs)), 4)}


groups = {"2000 steps, noise 1.0": [r for r in runs if r["n"] == 2000 and r["noise_sd"] == 1.0],
          "500 steps, noise 1.0": [r for r in runs if r["n"] == 500],
          "300 steps, noise 1.0": [r for r in runs if r["n"] == 300],
          "2000 steps, noise 2.0": [r for r in runs if r["noise_sd"] == 2.0]}
summary = {k: summarise(v) for k, v in groups.items()}
out = {"data": "SIMULATED", "runtime_s": round(time.perf_counter() - t0, 1), "summary": summary,
       "runs": runs}
(ROOT / "results" / "stress_method.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(summary, indent=2))
print("runtime", out["runtime_s"])
