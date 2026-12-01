"""Explain single failures with counterfactuals, and CHECK them (SIMULATED).

For every failure in regime 1, the twin answers: "would this failure have been avoided
if load had been 10% lower from 20 steps earlier?" as a probability. The simulator then
replays history with exactly that change and the same random noise, so we know whether
the failure really disappears. Writes results/counterfactual.json."""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from causaltwin import counterfactual as cf  # noqa: E402
from causaltwin import simulator, twin  # noqa: E402

truth = json.loads((ROOT / "data" / "truth.json").read_text())
disc = json.loads((ROOT / "results" / "discovery.json").read_text())
V, kpi, units = truth["variables"], truth["kpi"], truth["units"]
cands = truth["actionable"] + [truth["decoy"]]
HORIZON, PCT = 20, 10.0
RI = int(sys.argv[1]) if len(sys.argv) > 1 else 0
reg = truth["regimes"][RI]
df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
seg = df.iloc[reg["t_start"]:reg["t_end"]]
edges = [(e["source"], e["target"], e["lag"]) for e in disc["regimes"][RI]["bootstrap_confidence"]
         if e["confidence"] >= 0.9]
scm = twin.fit_scm(seg[V], edges)
fm = twin.fit_failure(seg[kpi], seg["failure"])
rp = cf.Replay(scm, seg.reset_index(drop=True))
T0 = reg["t_start"]

fail_t = [i for i, f in enumerate(seg["failure"].to_numpy()) if f == 1 and i >= 100]
rows = []
for v in cands:
    eff = twin.total_effect(scm, v, kpi)
    pct = (-1 if eff > 0 else 1) * PCT
    d = twin.to_model_delta(v, pct, units)
    for t in fail_t:
        x = rp.run(t - HORIZON, t, shift={v: d})[t, rp.idx[kpi]]
        pred = cf.p_avoided(fm, seg[kpi].iloc[t], x)
        sim = simulator.simulate(simulator.SimConfig(), shift={v: d}, shift_from=T0 + t - HORIZON)
        rows.append({"variable": v, "pct": pct, "t": T0 + t, "predicted_p_avoided": pred,
                     "actually_avoided": int(sim["failure"].iloc[T0 + t] == 0)})
res = pd.DataFrame(rows)

summary = {}
for v, g in res.groupby("variable"):
    base = g["actually_avoided"].mean()
    summary[v] = {"failures": len(g), "pct": float(g["pct"].iloc[0]),
                  "mean_predicted_p_avoided": float(g["predicted_p_avoided"].mean()),
                  "actually_avoided_rate": float(base),
                  "brier_twin": float(((g["predicted_p_avoided"] - g["actually_avoided"]) ** 2).mean()),
                  "brier_constant": float(((base - g["actually_avoided"]) ** 2).mean())}
    print(v, summary[v])
bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
g = res[res["variable"] == ("load" if RI == 0 else "spindle_speed")].copy()
g["bin"] = pd.cut(g["predicted_p_avoided"], bins, right=False)
calib = [{"bin": str(b), "n": int(len(x)), "predicted": float(x["predicted_p_avoided"].mean()),
          "actual": float(x["actually_avoided"].mean())}
         for b, x in g.groupby("bin", observed=True)]
print(pd.DataFrame(calib))

# one worked example, picked by a fixed rule: the last failure before the regime change
t_ex = max(fail_t)  # position within the regime
ex = cf.explain_failure(rp, fm, kpi, t_ex, cands, units, HORIZON, PCT, t_offset=T0)
sim_check = {}
for a in ex["actions"]:
    d = twin.to_model_delta(a["variable"], a["pct"], units)
    sim = simulator.simulate(simulator.SimConfig(), shift={a["variable"]: d},
                             shift_from=T0 + t_ex - HORIZON)
    a["actually_avoided"] = bool(sim["failure"].iloc[T0 + t_ex] == 0)
ex["sentence"] = cf.sentence(ex, kpi)
ex["window"] = {"t": list(range(T0 + t_ex - 40, T0 + t_ex + 6)),
                "observed": seg[kpi].iloc[t_ex - 40:t_ex + 6].round(3).tolist()}
best = ex["actions"][0]
xs = rp.run(t_ex - HORIZON, min(t_ex + 5, len(seg) - 1),
            shift={best["variable"]: twin.to_model_delta(best["variable"], best["pct"], units)})
ex["window"]["counterfactual"] = [round(float(x), 3) for x in xs[t_ex - 40:t_ex + 6, rp.idx[kpi]]]
print(ex["sentence"])
out = {"data": "SIMULATED", "horizon": HORIZON, "pct": PCT, "summary": summary,
       "calibration_load": calib, "calibration_variable": "load" if RI == 0 else "spindle_speed", "example": ex}
out["regime"] = reg["name"]
(ROOT / "results" / ("counterfactual.json" if RI == 0 else "counterfactual_regime2.json")).write_text(json.dumps(out, indent=2, default=float))
