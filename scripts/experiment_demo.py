"""Next-best experiment demo (SIMULATED). Hide the confounder (ambient temperature) from
the engine. Observational data then makes the decoy (fan current) look like a cause, and
the twin recommends changing it. The twin designs the smallest switchback test for each
lever, the test is run on the simulated plant with fresh noise, and links the test refutes
are removed. Writes results/experiment.json."""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from causaltwin import experiment as ex  # noqa: E402
from causaltwin import simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

truth = json.loads((ROOT / "data" / "truth.json").read_text())
kpi, units, hidden = truth["kpi"], truth["units"], truth["confounder"]
V = [v for v in truth["variables"] if v != hidden]
cands = truth["actionable"] + [truth["decoy"]]
reg = truth["regimes"][0]
df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t").iloc[reg["t_start"]:reg["t_end"]]

res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=truth["actionable"])
edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
scm = twin.fit_scm(df[V], edges)
fm = twin.fit_failure(df[kpi], df["failure"])
before = twin.smallest_fix(scm, fm, df[kpi], kpi, cands, units)


def real_cut(var, pct):
    """Apply a sustained change to the simulated plant (same noise) and measure the cut."""
    d = twin.to_model_delta(var, pct, units)
    sim = simulator.simulate(simulator.SimConfig(), shift={var: d})
    w = slice(reg["t_start"] + 50, reg["t_end"])
    base = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")["fail_prob"].iloc[w].mean()
    return float((base - sim["fail_prob"].iloc[w].mean()) / base)


tests = []
for i, v in enumerate(cands):
    plan = ex.design(scm, df[kpi], kpi, v, units)
    c = plan["chosen"]
    if c is None:
        tests.append({"plan": plan, "result": None})
        continue
    start = 100
    sched = ex.schedule(start, c["cycles"], plan["block"])
    cfg = simulator.SimConfig(seed=1000 + i, T=len(sched) + 50, regime_change_t=10**6)
    run = simulator.simulate(cfg, shift={v: c["delta"]}, schedule=sched)
    d = ex.cycle_differences(run[kpi].to_numpy(), start, c["cycles"], plan["block"], plan["settle"])
    out = ex.analyse(d, c["predicted_kpi_change"])
    base_run = simulator.simulate(cfg)
    out["peak_fail_prob_during_test"] = float(run["fail_prob"].iloc[start:].max())
    out["peak_fail_prob_without_test"] = float(base_run["fail_prob"].iloc[start:].max())
    tests.append({"plan": plan, "result": out})
    print(f"{v:>14}: change {c['pct']:+.0f}% for {c['steps']} steps ({c['cycles']} cycles) -> "
          f"predicted {c['predicted_kpi_change']:+.2f}, measured {out['estimate']:+.2f} "
          f"[{out['ci95'][0]:+.2f}, {out['ci95'][1]:+.2f}] -> {out['verdict']}")

# Repeatability: rerun every planned test with 50 different noise seeds.
repeat = {}
for t in tests:
    if not t["result"]:
        continue
    v, c, plan = t["plan"]["variable"], t["plan"]["chosen"], t["plan"]
    sched = ex.schedule(100, c["cycles"], plan["block"])
    counts = {}
    for seed in range(2000, 2050):
        cfg = simulator.SimConfig(seed=seed, T=len(sched) + 50, regime_change_t=10**6)
        run = simulator.simulate(cfg, shift={v: c["delta"]}, schedule=sched)
        d = ex.cycle_differences(run[kpi].to_numpy(), 100, c["cycles"], plan["block"], plan["settle"])
        verdict = ex.analyse(d, c["predicted_kpi_change"])["verdict"]
        counts[verdict] = counts.get(verdict, 0) + 1
    repeat[v] = counts
    print("repeat", v, counts)

refuted = [t["plan"]["variable"] for t in tests if t["result"] and t["result"]["verdict"] == "no effect"]
edges2 = [e for e in edges if not (e[0] in refuted and e[0] != e[1])]
scm2 = twin.fit_scm(df[V], edges2)
after_drop = twin.smallest_fix(scm2, fm, df[kpi], kpi, cands, units)
# confirmed levers: use the effect the experiment measured instead of the model's estimate
measured = {t["plan"]["variable"]: t["result"]["estimate"] / t["plan"]["chosen"]["delta"]
            for t in tests if t["result"] and t["result"]["verdict"] == "confirmed"}
after = twin.smallest_fix(scm2, fm, df[kpi], kpi, cands, units, effects=measured)


def summary(rec):
    best = next(r for r in rec if r["fix"])
    return {"sentence": twin.sentence(rec, units), "variable": best["variable"],
            "pct": best["fix"]["pct"], "predicted_cut": best["fix"]["rel_reduction"],
            "real_cut": real_cut(best["variable"], best["fix"]["pct"]),
            "decoy_effect": twin.total_effect_safe(rec, truth["decoy"])}


out = {"data": "SIMULATED", "hidden_variable": hidden,
       "decoy_links_found": [list(e) for e in edges if e[0] == truth["decoy"] and e[1] != e[0]],
       "before": summary(before), "tests": tests, "repeatability_50_seeds": repeat, "refuted": refuted,
       "after_dropping_refuted_links": summary(after_drop), "measured_effects": measured,
       "after": summary(after)}
print("before:", out["before"]["sentence"], "| real cut", round(out["before"]["real_cut"], 3))
print("drop:  ", out["after_dropping_refuted_links"]["sentence"], "| real cut", round(out["after_dropping_refuted_links"]["real_cut"], 3))
print("after: ", out["after"]["sentence"], "| real cut", round(out["after"]["real_cut"], 3))
(ROOT / "results" / "experiment.json").write_text(json.dumps(out, indent=2, default=float))
