"""Stress test the next-best experiment on 10 fresh simulated machines (SIMULATED).

Each machine: new random seed, confounder (ambient temperature) hidden from the engine.
Learn the twin from 2,000 steps, test every lever with a designed switchback experiment
on fresh noise, drop refuted links, use measured effects, and compare the real cut
(recommendation applied to that machine) before and after. Target: 50% cut.
Writes results/stress_experiment.json."""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from causaltwin import experiment as ex  # noqa: E402
from causaltwin import simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

truth = simulator.truth_dict()
kpi, units, hidden, decoy = truth["kpi"], truth["units"], truth["confounder"], truth["decoy"]
V = [v for v in truth["variables"] if v != hidden]
cands = truth["actionable"] + [decoy]
N = 2000


def real_cut(cfg, base, var, pct):
    sim = simulator.simulate(cfg, shift={var: twin.to_model_delta(var, pct, units)})
    w = slice(50, N)
    p0 = base["fail_prob"].iloc[w].mean()
    return float((p0 - sim["fail_prob"].iloc[w].mean()) / p0)


def best(rec):
    return next((r for r in rec if r["fix"]), None)


runs = []
SEEDS = range(int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else range(1, 11)
for seed in SEEDS:
    cfg = simulator.SimConfig(seed=seed, T=N + 200, regime_change_t=10**6)
    base = simulator.simulate(cfg)
    hist = base.iloc[:N]
    res = run_pcmci(hist[V], tau_max=3, alpha=0.01, exogenous=truth["actionable"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(hist[V], edges)
    fm = twin.fit_failure(hist[kpi], hist["failure"])
    b0 = best(twin.smallest_fix(scm, fm, hist[kpi], kpi, cands, units))
    decoy_effect = twin.total_effect(scm, decoy, kpi)
    verdicts, measured, measured_all = {}, {}, {}
    for i, v in enumerate(cands):
        plan = ex.design(scm, hist[kpi], kpi, v, units)
        c = plan["chosen"]
        if c is None:
            verdicts[v] = "not tested"
            continue
        sched = ex.schedule(100, c["cycles"], plan["block"])
        fcfg = simulator.SimConfig(seed=5000 + 100 * seed + i, T=len(sched) + 50, regime_change_t=10**6)
        run = simulator.simulate(fcfg, shift={v: c["delta"]}, schedule=sched)
        d = ex.cycle_differences(run[kpi].to_numpy(), 100, c["cycles"], plan["block"], plan["settle"])
        r = ex.analyse(d, c["predicted_kpi_change"])
        verdicts[v] = r["verdict"]
        measured_all[v] = r["estimate"] / c["delta"]
        if r["verdict"] == "confirmed":
            measured[v] = r["estimate"] / c["delta"]
    refuted = [v for v, x in verdicts.items() if x == "no effect"]
    edges2 = [e for e in edges if not (e[0] in refuted and e[0] != e[1])]
    scm2 = twin.fit_scm(hist[V], edges2)
    b1 = best(twin.smallest_fix(scm2, fm, hist[kpi], kpi, cands, units, effects=measured))
    b2 = best(twin.smallest_fix(scm, fm, hist[kpi], kpi, cands, units, effects=measured_all))
    bd = best(twin.smallest_fix(scm2, fm, hist[kpi], kpi, cands, units))
    row = {"seed": seed, "before_variable": b0["variable"] if b0 else None, "decoy_effect_hidden": decoy_effect, "verdicts": verdicts,
           "before": {"variable": b0["variable"], "pct": b0["fix"]["pct"],
                      "real_cut": real_cut(cfg, base, b0["variable"], b0["fix"]["pct"])} if b0 else None,
           "after": {"variable": b1["variable"], "pct": b1["fix"]["pct"],
                     "real_cut": real_cut(cfg, base, b1["variable"], b1["fix"]["pct"])} if b1 else None,
           "after_drop_only": {"variable": bd["variable"], "pct": bd["fix"]["pct"],
                               "real_cut": real_cut(cfg, base, bd["variable"], bd["fix"]["pct"])} if bd else None,
           "after_measured_all": {"variable": b2["variable"], "pct": b2["fix"]["pct"],
                                  "real_cut": real_cut(cfg, base, b2["variable"], b2["fix"]["pct"])} if b2 else None}
    runs.append(row)
    print(seed, f"decoy effect {decoy_effect:+.2f}", verdicts,
          "before", row["before"] and round(row["before"]["real_cut"], 3),
          "after", row["after"] and round(row["after"]["real_cut"], 3),
          "B", row["after_measured_all"] and (row["after_measured_all"]["variable"], round(row["after_measured_all"]["real_cut"], 3)))

ok = [r for r in runs if r["before"] and r["after"]]
err_b = [abs(r["before"]["real_cut"] - 0.5) for r in ok]
err_a = [abs(r["after"]["real_cut"] - 0.5) for r in ok]
summary = {
    "machines": len(runs),
    "decoy_looks_causal_when_hidden": sum(abs(r["decoy_effect_hidden"]) > 0.05 for r in runs),
    "decoy_verdicts": {k: sum(r["verdicts"].get(decoy) == k for r in runs)
                       for k in ("no effect", "confirmed", "inconclusive", "opposite", "not tested")},
    "real_lever_verdicts": {k: sum(x == k for r in runs for v, x in r["verdicts"].items() if v != decoy)
                            for k in ("confirmed", "no effect", "inconclusive", "opposite", "not tested")},
    "mean_real_cut_before": float(np.mean([r["before"]["real_cut"] for r in ok])),
    "mean_real_cut_after": float(np.mean([r["after"]["real_cut"] for r in ok])),
    "mean_abs_gap_to_target_before_pts": 100 * float(np.mean(err_b)),
    "mean_abs_gap_to_target_after_pts": 100 * float(np.mean(err_a)),
    "after_closer_to_target": sum(a < b for a, b in zip(err_a, err_b)),
}
okb = [r for r in runs if r["before"] and r["after_measured_all"]]
okd = [r for r in runs if r["before"] and r["after_drop_only"]]
summary["D_mean_real_cut"] = float(np.mean([r["after_drop_only"]["real_cut"] for r in okd]))
summary["D_mean_abs_gap_pts"] = 100 * float(np.mean([abs(r["after_drop_only"]["real_cut"] - 0.5) for r in okd]))
summary["D_closer_than_before"] = sum(abs(r["after_drop_only"]["real_cut"] - 0.5) < abs(r["before"]["real_cut"] - 0.5) for r in okd)
summary["D_worse_than_before"] = sum(abs(r["after_drop_only"]["real_cut"] - 0.5) > abs(r["before"]["real_cut"] - 0.5) + 1e-9 for r in okd)
summary["B_mean_real_cut"] = float(np.mean([r["after_measured_all"]["real_cut"] for r in okb]))
summary["B_mean_abs_gap_pts"] = 100 * float(np.mean([abs(r["after_measured_all"]["real_cut"] - 0.5) for r in okb]))
summary["B_closer_than_before"] = sum(abs(r["after_measured_all"]["real_cut"] - 0.5) < abs(r["before"]["real_cut"] - 0.5) for r in okb)
print(json.dumps(summary, indent=2))
(ROOT / "results" / "stress_experiment.json").write_text(
    json.dumps({"data": "SIMULATED", "summary": summary, "runs": runs}, indent=2, default=float))
