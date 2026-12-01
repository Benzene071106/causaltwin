"""Day 3: data -> discovered graph -> fitted twin -> what-if -> smallest fix,
then CHECK the recommendation by actually running the intervention in the simulator.

All data is SIMULATED. Writes results/recommendations.json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from causaltwin import simulator, twin  # noqa: E402

df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
truth = json.loads((ROOT / "data" / "truth.json").read_text())
disc = json.loads((ROOT / "results" / "discovery.json").read_text())
V, kpi, units = truth["variables"], truth["kpi"], truth["units"]
# Operators can change setpoints; we also let them "change" the decoy sensor to show
# what a correlation-driven tool would have recommended.
candidates = truth["actionable"] + [truth["decoy"]]

out = {"data": "SIMULATED", "target_rel_reduction": 0.5, "regimes": []}
for reg, dreg in zip(truth["regimes"], disc["regimes"]):
    t0 = time.perf_counter()
    seg = df.iloc[reg["t_start"]:reg["t_end"]]
    edges = [(e["source"], e["target"], e["lag"]) for e in dreg["bootstrap_confidence"]
             if e["confidence"] >= 0.9]  # stable graph incl. self-lags
    scm = twin.fit_scm(seg[V], edges)
    fm = twin.fit_failure(seg[kpi], seg["failure"])
    rec = twin.smallest_fix(scm, fm, seg[kpi], kpi, candidates, units, target_rel_reduction=0.5)
    latency_ms = (time.perf_counter() - t0) * 1000

    # Ground-truth check: re-run the simulator with the recommended shift (same noise)
    # and measure the real failure-probability change in this regime's window.
    checks = []
    for r in rec:
        pct = r["fix"]["pct"] if r["fix"] else (-1 if r["total_effect_on_kpi"] > 0 else 1) * r["max_pct"]
        d = twin.to_model_delta(r["variable"], pct, units)
        sim = simulator.simulate(simulator.SimConfig(), shift={r["variable"]: d})
        w = slice(reg["t_start"] + 50, reg["t_end"])  # skip transient
        p0 = df["fail_prob"].iloc[w].mean()
        p1 = sim["fail_prob"].iloc[w].mean()
        pred = twin.what_if(scm, fm, seg[kpi], kpi, {r["variable"]: d})
        checks.append({"variable": r["variable"], "pct": pct,
                       "predicted_rel_reduction": pred["rel_reduction"],
                       "simulated_rel_reduction": float((p0 - p1) / p0)})

    s = twin.sentence(rec, units)
    print(f"\n[{reg['name']}] {s}")
    for c in checks:
        print(f"   {c['variable']:>14} {c['pct']:+6.1f}%  predicted {100*c['predicted_rel_reduction']:6.1f}%"
              f"   simulator {100*c['simulated_rel_reduction']:6.1f}%")
    print(f"   fit + optimise latency: {latency_ms:.0f} ms")
    out["regimes"].append({"name": reg["name"], "sentence": s, "recommendations": rec,
                           "simulator_check": checks, "failure_model": vars(fm),
                           "latency_ms": latency_ms})

(ROOT / "results" / "recommendations.json").write_text(json.dumps(out, indent=2, default=float))
