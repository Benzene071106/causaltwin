"""Day 1: generate the simulated machine data + ground truth, run the naive baseline."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin import simulator  # noqa: E402
from causaltwin.baselines import lagged_correlation_parents  # noqa: E402
import pandas as pd  # noqa: E402

csv_path, truth_path = simulator.write(ROOT / "data")
df = pd.read_csv(csv_path, index_col="t")
truth = json.loads(truth_path.read_text())
sensors = df[truth["variables"]]

base = lagged_correlation_parents(sensors, truth["kpi"], max_lag=3, threshold=0.3)
print(base.to_string(index=False))
decoy_flagged = bool(base.loc[base.source == truth["decoy"], "flagged"].iloc[0])
print(f"\nfailure rate: {df.failure.mean():.3f}   decoy '{truth['decoy']}' flagged by naive baseline: {decoy_flagged}")

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "baseline_lagged_corr.json").write_text(json.dumps({
    "method": "max |lagged Pearson corr| over lags 1-3, threshold 0.3",
    "data": "SIMULATED",
    "decoy_flagged": decoy_flagged,
    "table": base.to_dict(orient="records"),
}, indent=2))
