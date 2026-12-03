"""Does the worst-10% (CVaR) rule deliver what it promises, and does it survive a plant change?

On 50 fresh simulated machines (seeds 22000-22049), graph discovered by PCMCI:
  1. Point fix (best-estimate twin, aimed at a 50% cut) vs robust fix (smallest change
     whose mean predicted cut over the worst 10% of 100 bootstrap twins reaches 50%).
     The simulator, with the same noise, judges how often each really reaches 50%.
  2. Price of safety: how much larger the robust change is.
  3. Our twist, stale worst case: the same machine after the regime-2 plant change
     (degraded coolant). Apply the regime-1 robust fix unchanged and measure how
     often it still reaches 50%; then re-learn on regime-2 data and re-plan.
ALL DATA SIMULATED. Writes results/robust_eval.json.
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

from causaltwin import robust, simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

T = simulator.truth_dict()
V, K, U, ACT = T["variables"], T["kpi"], T["units"], T["actionable"]
SEEDS = list(range(22000, 22050))
TARGET = 0.5


def cfg_for(seed, regime):
    r = simulator.BASE_EDGES if regime == 1 else simulator.regime2_edges()
    return simulator.SimConfig(seed=seed, T=2000, regime_change_t=2000, regimes=[r, r])


def real_cut(cfg, base, lever, pct):
    sim = simulator.simulate(cfg, shift={lever: twin.to_model_delta(lever, pct, U)})
    p0, p1 = base["fail_prob"].iloc[50:].mean(), sim["fail_prob"].iloc[50:].mean()
    return float((p0 - p1) / p0)


def plan(df):
    res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=T["exogenous"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(df[V], edges)
    fm = twin.fit_failure(df[K], df["failure"])
    point = next(r for r in twin.smallest_fix(scm, fm, df[K], K, ACT, U, TARGET) if r["fix"])
    tw = robust.bootstrap_twins(df[V + ["failure"]], edges, K, ACT, B=100)
    rb = next((r for r in robust.robust_fix(tw, ACT, U, TARGET) if r["fix"]), None)
    return point, rb, tw


def machine(seed):
    c1, c2 = cfg_for(seed, 1), cfg_for(seed, 2)
    d1, d2 = simulator.simulate(c1), simulator.simulate(c2)
    point, rb, tw = plan(d1)
    out = {"seed": seed,
           "point": {"lever": point["variable"], "pct": point["fix"]["pct"],
                     "real": real_cut(c1, d1, point["variable"], point["fix"]["pct"])}}
    if rb:
        out["robust"] = {"lever": rb["variable"], "pct": rb["fix"]["pct"], "cvar10": rb["fix"]["cvar10"],
                         "real": real_cut(c1, d1, rb["variable"], rb["fix"]["pct"])}
        # stale worst case: same fix, plant changed
        stale_dist = robust.risk_summary(robust.cut_distribution(
            robust.bootstrap_twins(d2[V + ["failure"]], [(s, t, l) for s, t, l in _edges(d2)], K, ACT, B=100),
            rb["variable"], rb["fix"]["pct"], U))
        out["stale"] = {"real": real_cut(c2, d2, rb["variable"], rb["fix"]["pct"]),
                        "relearned_cvar10_of_old_fix": stale_dist["cvar10"]}
        _, rb2, _ = plan(d2)
        if rb2:
            out["replanned"] = {"lever": rb2["variable"], "pct": rb2["fix"]["pct"],
                                "real": real_cut(c2, d2, rb2["variable"], rb2["fix"]["pct"])}
    return out


def _edges(df):
    res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=T["exogenous"])
    return [(e["source"], e["target"], e["lag"]) for e in res["edges"]]


if __name__ == "__main__":
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=-1)(delayed(machine)(s) for s in SEEDS)
    rr = [r for r in rows if "robust" in r]
    hit = lambda xs: int(sum(x >= TARGET - 1e-9 for x in xs))  # noqa: E731
    summary = {
        "machines": len(rows), "target_cut_pct": 100 * TARGET,
        "point_fix_reached_target": hit([r["point"]["real"] for r in rows]),
        "point_fix_mean_real_cut_pct": round(100 * float(np.mean([r["point"]["real"] for r in rows])), 1),
        "point_fix_mean_abs_pct": round(float(np.mean([abs(r["point"]["pct"]) for r in rows])), 1),
        "robust_fix_found": len(rr),
        "robust_fix_reached_target": hit([r["robust"]["real"] for r in rr]),
        "robust_fix_mean_real_cut_pct": round(100 * float(np.mean([r["robust"]["real"] for r in rr])), 1),
        "robust_fix_worst_real_cut_pct": round(100 * float(np.min([r["robust"]["real"] for r in rr])), 1),
        "robust_fix_mean_abs_pct": round(float(np.mean([abs(r["robust"]["pct"]) for r in rr])), 1),
        "after_plant_change_old_robust_fix_reached_target": hit([r["stale"]["real"] for r in rr]),
        "after_plant_change_old_fix_mean_real_cut_pct": round(100 * float(np.mean([r["stale"]["real"] for r in rr])), 1),
        "after_plant_change_relearned_cvar10_flags_old_fix": int(sum(r["stale"]["relearned_cvar10_of_old_fix"] < TARGET for r in rr)),
        "replanned_reached_target": hit([r["replanned"]["real"] for r in rr if "replanned" in r]),
        "replanned_found": sum("replanned" in r for r in rr),
    }
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "seeds": [SEEDS[0], SEEDS[-1]],
           "runtime_s": round(time.perf_counter() - t0, 1), "summary": summary, "machines": rows}
    (ROOT / "results" / "robust_eval.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
