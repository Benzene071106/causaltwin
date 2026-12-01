"""Measure the numbers the SNH'26 AI-track checklist asks for: runtimes,
end-to-end latency and peak memory. CPU only. Writes results/benchmark.json."""
import json
import os
import platform
import resource
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from causaltwin import ai4i, simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402


def timed(fn, n=1):
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    return out, (time.perf_counter() - t) / n


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KB


truth = simulator.truth_dict()
V, kpi, units = truth["variables"], truth["kpi"], truth["units"]
res = {"cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
       "python": platform.python_version(), "gpu": "none", "llm": "none", "vector_db": "none"}

df, res["simulate_3000_steps_s"] = timed(lambda: simulator.simulate(simulator.SimConfig()))
seg = df.iloc[:2000]
r, res["pcmci_2000x9_s"] = timed(lambda: run_pcmci(seg[V], tau_max=3, alpha=0.01, exogenous=truth["exogenous"]))
edges = [(e["source"], e["target"], e["lag"]) for e in r["edges"]]
scm, res["fit_twin_ms"] = timed(lambda: twin.fit_scm(seg[V], edges), 5)
res["fit_twin_ms"] *= 1000
fm = twin.fit_failure(seg[kpi], seg["failure"])
_, res["what_if_ms"] = timed(lambda: twin.what_if(scm, fm, seg[kpi], kpi, {"load": -1.5}), 200)
res["what_if_ms"] *= 1000
cands = truth["actionable"] + [truth["decoy"]]
_, res["smallest_fix_ms"] = timed(lambda: twin.smallest_fix(scm, fm, seg[kpi], kpi, cands, units), 3)
res["smallest_fix_ms"] *= 1000


def e2e():
    rr = run_pcmci(seg[V], tau_max=3, alpha=0.01, exogenous=truth["exogenous"])
    s = twin.fit_scm(seg[V], [(e["source"], e["target"], e["lag"]) for e in rr["edges"]])
    f = twin.fit_failure(seg[kpi], seg["failure"])
    return twin.sentence(twin.smallest_fix(s, f, seg[kpi], kpi, cands, units), units)


_, res["end_to_end_data_to_recommendation_s"] = timed(e2e)

a = ai4i.load(ROOT / "data" / "ai4i2020.csv")
rules, res["ai4i_learn_rules_s"] = timed(lambda: ai4i.learn_rules(a))
_, res["ai4i_fix_287_machines_s"] = timed(lambda: ai4i.fix_table(a, rules["learned"]))

disc = json.loads((ROOT / "results" / "discovery.json").read_text())
dyn = json.loads((ROOT / "results" / "dynamic.json").read_text())
res["bootstrap_100_regime1_s"] = disc["regimes"][0]["runtime_s"]["bootstrap"]
res["bootstrap_100_regime2_s"] = disc["regimes"][1]["runtime_s"]["bootstrap"]
res["dynamic_13_windows_s"] = dyn["runtime_s"]
res["peak_ram_mb"] = round(peak_mb(), 1)
res = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}
(ROOT / "results" / "benchmark.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
