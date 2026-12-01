"""Day 4: sliding-window dynamic causal graph over the SIMULATED run.

Writes results/dynamic.json. Each window is scored against the true graph of the
regime it sits in (windows that straddle the change are marked 'mixed').
"""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from causaltwin.discovery import score  # noqa: E402
from causaltwin.dynamic import persistent_edges, sliding_windows  # noqa: E402

df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
truth = json.loads((ROOT / "data" / "truth.json").read_text())
V, rc = truth["variables"], truth["regime_change_t"]
true_sets = [{(e["source"], e["target"], e["lag"]) for e in r["edges"] if not e["self_lag"]}
             for r in truth["regimes"]]

t0 = time.perf_counter()
wins = sliding_windows(df[V], window=600, step=200, exogenous=truth["exogenous"])
runtime = time.perf_counter() - t0
pers = persistent_edges(wins)

for w, p in zip(wins, pers):
    w["persistent"] = [list(k) for k in sorted(p)]
    if w["t_end"] <= rc:
        w["regime"], tset = "regime_1", true_sets[0]
    elif w["t_start"] >= rc:
        w["regime"], tset = "regime_2", true_sets[1]
    else:
        w["regime"], tset = "mixed", None
    if tset is not None:
        s = score(p, tset)
        w["score_persistent"] = {k: s[k] for k in ("precision", "recall", "f1", "shd_summary")}
    flag = "spindle->motor_temp" if ("spindle_speed", "motor_temp", 1) in p else ""
    print(f"t {w['t_start']:4d}-{w['t_end']:4d} {w['regime']:9s} "
          f"{w.get('score_persistent', {})} {flag}")

out = {"data": "SIMULATED", "window": 600, "step": 200, "tau_max": 3, "alpha": 0.01,
       "regime_change_t": rc, "runtime_s": round(runtime, 1), "windows": wins}
(ROOT / "results" / "dynamic.json").write_text(json.dumps(out, indent=2))
print(f"{len(wins)} windows in {runtime:.1f}s")
