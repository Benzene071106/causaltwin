"""Scrambled-clock control for the discovery engine (pre-registered in
docs/scrambled-clock-preregistration.md, run once). SIMULATED data.

Writes results/scrambled_clock.json.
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

from causaltwin.discovery import edge_set, run_pcmci  # noqa: E402
from causaltwin.nullcheck import scrambled_clock_control  # noqa: E402

N_DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
SEED = 7100

df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
truth = json.loads((ROOT / "data" / "truth.json").read_text())
V = truth["variables"]


def discover(frame: pd.DataFrame) -> set:
    return edge_set(run_pcmci(frame, tau_max=3, alpha=0.01, exogenous=truth["exogenous"])["edges"])


out = {"data": "SIMULATED", "protocol": "docs/scrambled-clock-preregistration.md",
       "settings": {"tau_max": 3, "alpha": 0.01, "draws": N_DRAWS, "seed": SEED,
                    "offset_fraction": [0.2, 0.8]}, "regimes": []}
t0 = time.perf_counter()
for reg in truth["regimes"]:
    seg = df[V].iloc[reg["t_start"]:reg["t_end"]].reset_index(drop=True)
    true_edges = {(e["source"], e["target"], e["lag"]) for e in reg["edges"] if not e["self_lag"]}
    res = scrambled_clock_control(seg, true_edges, discover, n_draws=N_DRAWS, seed=SEED)
    out["regimes"].append({"name": reg["name"], **res})
    print(reg["name"], "real F1 %.3f | scrambled mean %.3f max %.3f | links claimed mean %.1f | passed %s"
          % (res["real"]["f1"], res["scrambled"]["f1_mean"], res["scrambled"]["f1_max"],
             res["scrambled"]["links_claimed_mean"], res["passed"]))
out["runtime_s"] = round(time.perf_counter() - t0, 1)
out["passed_all"] = all(r["passed"] for r in out["regimes"])
(ROOT / "results" / "scrambled_clock.json").write_text(json.dumps(out, indent=1))
print("runtime", out["runtime_s"], "s")
