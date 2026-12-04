"""Red-team part 2: units, scaling, derived failure, small samples, missing data, low target."""
import json, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts/redteam")
from causaltwin import pipeline
from breaks import sim
warnings.filterwarnings("ignore")

def two_causes(seed, T=3000):
    rng = np.random.default_rng(seed); e = rng.normal(size=(T + 50, 3))
    a = np.full(T + 50, 10.); b = np.full(T + 50, 10.); y = np.full(T + 50, 50.)
    for t in range(1, T + 50):
        a[t] = 10 + .7 * (a[t-1] - 10) + e[t, 0]
        b[t] = 10 + .7 * (b[t-1] - 10) + e[t, 1]
        y[t] = 50 + .5 * (y[t-1] - 50) + 1.5 * (a[t-1] - 10) + 1.0 * (b[t-1] - 10) + e[t, 2]
    df = pd.DataFrame({"a": a[50:], "b": b[50:], "y": y[50:]})
    p = 1 / (1 + np.exp(-(-3 + (df.y - 50))))
    df["failure"] = (np.random.default_rng(seed + 9).uniform(size=len(df)) < p).astype(int)
    return df

def pick(r):
    best = next((x for x in r["recommendation"] if x["fix"]), None)
    return (best["variable"], best["fix"]["pct"], round(best["fix"]["rel_reduction"], 3)) if best else None

out = {}
df = two_causes(0)
out["units_as_is"] = pick(pipeline.analyse(df, "y", ["a", "b"], ["a", "b"]))
k = df.copy(); k["b"] = k["b"] + 273.15            # same sensor, logged in kelvin
out["units_b_in_kelvin"] = pick(pipeline.analyse(k, "y", ["a", "b"], ["a", "b"]))
z = df.copy()
for c in ("a", "b", "y"):
    z[c] = (z[c] - z[c].mean()) / z[c].std()        # z-scored export (common from historians/Kaggle)
r = pipeline.analyse(z, "y", ["a", "b"], ["a", "b"])
out["zscored"] = {"pick": pick(r), "plan": r["plan"]["kind"], "sentence": r["plan_sentence"][:200]}
# derived failure, KPI where LOW is bad (e.g. yield, oil pressure)
d = df.drop(columns="failure").copy(); d["y"] = 100 - d["y"]    # 'yield': failure really = low values
r = pipeline.analyse(d, "y", ["a", "b"], ["a", "b"])
out["derived_failure_low_is_bad"] = {"pick": pick(r), "derived": r["failure_derived"], "sentence": r["sentence"][:200]}
# small samples
for n in (100, 150, 300):
    res = []
    for s in range(10):
        try:
            r = pipeline.analyse(sim("control", s).loc[:, ["a", "b", "y", "failure"]].iloc[:n].reset_index(drop=True), "y", ["a", "b"], ["a", "b"])
            res.append((pick(r) or ("none",))[0] if r["plan"]["kind"] != "maintenance" else "maint")
        except ValueError as e:
            res.append("err:" + str(e)[:40])
    out[f"small_n_{n}"] = res
# hidden confounder at a lower target (operator asks for a 20% cut)
res = []
for s in range(5):
    r = pipeline.analyse(sim("hidden_confounder", s)[["a", "b", "y", "failure"]], "y", ["a", "b"], ["a", "b"], target_rel_reduction=0.2)
    res.append(pick(r))
out["hidden_confounder_target20"] = res
# u-shape offset, 50% target asks for a move that OVERSHOOTS the optimum? check 80% target
res = []
for s in range(3):
    r = pipeline.analyse(sim("u_shape_offset", s)[["a", "b", "y", "failure"]], "y", ["a", "b"], ["a", "b"], target_rel_reduction=0.8)
    res.append(pick(r))
out["u_shape_offset_target80"] = res
print(json.dumps(out, indent=1, default=str))
