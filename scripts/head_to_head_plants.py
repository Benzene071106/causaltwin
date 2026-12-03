"""Head-to-head on 200 DIFFERENT simulated plants (one per seed), not noise replicates of
one plant. Protocol: docs/review-reruns-preregistration.md, part A (committed first).
Methods, conditions, 10% change and scoring are exactly those of scripts/head_to_head.py;
only the plant changes per seed (simulator.random_plant). ALL DATA SIMULATED.
Writes results/head_to_head_plants.json. Run once.
"""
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

import head_to_head as hh  # noqa: E402

SEEDS = list(range(30000, 30200))

if __name__ == "__main__":
    t0 = time.perf_counter()
    conds = {"regime 1": (1, ()), "regime 2": (2, ()),
             "regime 1, confounder hidden": (1, ("ambient_temp",))}
    jobs = [(name, s, r, hide) for name, (r, hide) in conds.items() for s in SEEDS]
    eps = Parallel(n_jobs=-1)(delayed(hh.episode)(s, r, hide, random_plant=True) for _, s, r, hide in jobs)
    for (name, *_), e in zip(jobs, eps):
        e["condition"] = name
    summary = {name: hh.summarise([e for e in eps if e["condition"] == name]) for name in conds}
    for name in conds:
        best = {}
        for e in eps:
            if e["condition"] == name:
                k = f'{"-" if e["oracle"]["direction"] < 0 else "+"}{e["oracle"]["lever"]}'
                best[k] = best.get(k, 0) + 1
        summary[name]["best_lever_varies_across_plants"] = best
    out = {"data": "SIMULATED, a different plant per seed", "protocol": __doc__.strip(),
           "seeds": [SEEDS[0], SEEDS[-1]], "runtime_s": round(time.perf_counter() - t0, 1),
           "summary": summary, "episodes": eps}
    (ROOT / "results" / "head_to_head_plants.json").write_text(json.dumps(out, indent=2, default=float))
    for name, s in summary.items():
        print(name, {m: (s[m]["mean_real_cut_pct"], s[m].get("matched_oracle"), s[m]["worse_than_doing_nothing"])
                     for m in hh.METHODS}, s["causaltwin_prediction_abs_error_pts_mean"], s["best_lever_varies_across_plants"])
    print("runtime", out["runtime_s"])
