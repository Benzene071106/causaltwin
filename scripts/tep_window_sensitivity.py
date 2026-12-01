"""Sensitivity of the Tennessee Eastman result to the diagnosis window (stress test).

The method in tep_rca.py uses 60 samples (3 h) after the fault; that choice was made on
the training fault files. This script does NOT choose anything: it only reports how
top-1 / top-3 change for windows of 20, 60, 120 and 200 samples, on both splits, so a
reader can see whether the headline depends on a lucky window.
Writes results/tep_window_sensitivity.json.
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from causaltwin import tep  # noqa: E402

DATA = ROOT / "data" / "tep"
WINDOWS = (20, 60, 120, 200)

normal = tep.load_normal(DATA)
model = tep.MechanismModel(normal, tep.discover(normal))
faults = {"dev": {i: (tep.read(DATA / f"d{i:02d}.dat"), 0) for i in tep.ROOT_SITES},
          "test": {i: (tep.load_fault(DATA, i), tep.FAULT_START) for i in tep.ROOT_SITES}}
out = {"data": "Tennessee Eastman Process benchmark (simulator, not real plant data)",
       "faults": len(tep.ROOT_SITES), "note": "reported, not used to choose the window",
       "windows": {}}
for w in WINDOWS:
    out["windows"][w] = {}
    for split, fs in faults.items():
        tally = {m: {"top1": 0, "top3": 0} for m in ("loudest", "first_alarm", "causal")}
        for idv, (f, start) in fs.items():
            rk = tep.rankings(model, normal, f, start, w)
            for m, r in rk.items():
                pos = tep.site_rank(r, tep.ROOT_SITES[idv]["sites"])
                tally[m]["top1"] += pos == 1
                tally[m]["top3"] += pos <= 3
        out["windows"][w][split] = tally
        print(w, split, tally)
(ROOT / "results" / "tep_window_sensitivity.json").write_text(json.dumps(out, indent=2))
