"""Root-cause diagnosis on the Tennessee Eastman Process benchmark (52 variables).

Protocol (fixed before looking at test results):
  1. Ground truth = ROOT_SITES in causaltwin/tep.py, committed before any run.
  2. Learn the causal graph and the structural equations on normal data (d00.dat).
  3. Choose the method on the TRAINING fault files (dXX.dat). Chosen: largest
     mechanism break (residual) in the first 60 samples (3 h) after the fault.
  4. Report once on the TEST fault files (dXX_te.dat, fault from sample 160).
Baselines: loudest symptom (largest deviation from normal) and first alarm (first
variable outside its normal 99.9% band for 3 samples in a row).
TEP is a simulator of a real plant by Eastman Chemical, NOT real plant data.
Writes results/tep.json.
"""
import json
import sys
import time
import urllib.request
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from causaltwin import tep  # noqa: E402

DATA = ROOT / "data" / "tep"
WINDOW = 60
DATA.mkdir(parents=True, exist_ok=True)
files = ["d00.dat"] + [f"d{i:02d}{s}.dat" for i in tep.ROOT_SITES for s in ("", "_te")]
for fn in files:
    if not (DATA / fn).exists():
        urllib.request.urlretrieve(tep.URL.format(fn), DATA / fn)

normal = tep.load_normal(DATA)
t0 = time.perf_counter()
links = tep.discover(normal)
t_disc = time.perf_counter() - t0
model = tep.MechanismModel(normal, links)

out = {"data": "Tennessee Eastman Process benchmark (simulated chemical plant, Downs & Vogel 1993; "
               "closed-loop data by Russell, Chiang & Braatz 2000)",
       "variables": len(normal.columns), "normal_samples": len(normal),
       "window_samples": WINDOW, "window_minutes": WINDOW * tep.MINUTES_PER_SAMPLE,
       "discovery_runtime_s": round(t_disc, 1),
       "links": {"directed": sum(e["type"] == "-->" for e in links),
                 "same_sample_directed": sum(e["type"] == "-->" and e["lag"] == 0 for e in links)},
       "method_chosen_on": "training fault files (dXX.dat)", "splits": {}}
for split in ("dev", "test"):
    rows, tally = [], {m: {"top1": 0, "top3": 0} for m in ("loudest", "first_alarm", "causal")}
    for idv, info in tep.ROOT_SITES.items():
        if split == "dev":
            f, start = tep.read(DATA / f"d{idv:02d}.dat"), 0
        else:
            f, start = tep.load_fault(DATA, idv), tep.FAULT_START
        rk = tep.rankings(model, normal, f, start, WINDOW)
        row = {"idv": idv, "fault": info["name"], "root_sites": info["sites"],
               "causal_top3": rk["causal"][:3], "loudest_top3": rk["loudest"][:3]}
        for m, r in rk.items():
            pos = tep.site_rank(r, info["sites"])
            row[f"rank_{m}"] = pos
            tally[m]["top1"] += pos == 1
            tally[m]["top3"] += pos <= 3
        rows.append(row)
    out["splits"][split] = {"faults": len(rows), "summary": tally, "per_fault": rows}
    print(split, tally)

# showcase series for the app: fault 7 (C header pressure loss), test file
f7 = tep.load_fault(DATA, 7)
seg = slice(tep.FAULT_START - 20, tep.FAULT_START + WINDOW)
show = ["XMV4", "XMEAS7", "XMEAS13", "XMEAS16"]
out["showcase"] = {"idv": 7, "t": list(range(seg.start, seg.stop)),
                   "raw_z": {v: model.raw_z(f7)[v].iloc[seg].round(2).tolist() for v in show},
                   "residual_z": {v: model.residual_z(f7)[v].iloc[seg].round(2).tolist() for v in show}}
out["labels"] = tep.LABELS
(ROOT / "results" / "tep.json").write_text(json.dumps(out, indent=2, default=float))
print("discovery", round(t_disc, 1), "s")
