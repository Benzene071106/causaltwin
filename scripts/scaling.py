"""How does CausalTwin scale with the number of sensors? (SIMULATED)

Random sparse linear lagged causal models with N = 9, 20, 52 and 100 variables
(each variable: AR(1) memory plus 1-2 random lagged parents, lags 1-3), 2,000 steps,
1 seed each by default (PCMCI at 100 variables takes about 20 minutes). For each N: PCMCI
runtime on one core, the false links it finds with and without false-discovery-rate
control (Benjamini-Hochberg, same run), twin fit, one what-if, the smallest-fix
search over 5 levers, the plant-change monitor over 2,000 steps, peak memory, and
graph precision / recall against the known truth. Writes results/scaling.json."""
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from causaltwin import drift, twin  # noqa: E402
from causaltwin.discovery import edge_set, run_pcmci, score  # noqa: E402

SIZES = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [9, 20, 52, 100]
SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
OUT = sys.argv[3] if len(sys.argv) > 3 else "scaling.json"
T = 2000


def random_scm(n, seed):
    rng = np.random.default_rng(seed)
    edges = {(i, i, 1): rng.uniform(0.3, 0.6) for i in range(n)}
    for j in range(1, n):
        for i in rng.choice(j, size=min(j, rng.integers(1, 3)), replace=False):
            edges[(int(i), j, int(rng.integers(1, 4)))] = rng.choice([-1, 1]) * rng.uniform(0.3, 0.5)
    X = np.zeros((T + 200, n))
    noise = rng.normal(size=X.shape)
    for t in range(3, T + 200):
        x = noise[t].copy()
        for (i, j, lag), c in edges.items():
            x[j] += c * X[t - lag, i]
        X[t] = x
    names = [f"x{i}" for i in range(n)]
    truth = {(names[i], names[j], lag) for (i, j, lag) in edges if i != j}
    return pd.DataFrame(X[200:], columns=names), truth


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


rows = []
for n in SIZES:
    for seed in range(SEEDS):
        df, truth = random_scm(n, 100 * n + seed)
        res, t_pcmci = timed(lambda: run_pcmci(df, tau_max=3, alpha=0.01))
        edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
        s = score(edge_set(res["edges"]), truth)
        # same run, false-discovery-rate control (Benjamini-Hochberg over all lagged tests)
        pm = res["p_matrix"][:, :, 1:]
        q = multipletests(pm.ravel(), method="fdr_bh")[1].reshape(pm.shape)
        names = list(df.columns)
        fdr_found = {(names[i], names[j], tau + 1) for i, j, tau in zip(*np.where(q < 0.01)) if i != j}
        s_fdr = score(fdr_found, truth)
        kpi = df.columns[-1]
        fail = pd.Series((df[kpi] > df[kpi].quantile(0.85)).astype(int))
        scm, t_fit = timed(lambda: twin.fit_scm(df, edges))
        fm = twin.fit_failure(df[kpi], fail)
        levers = list(df.columns[:5])
        units = {v: {"nominal": 10.0, "scale": 1.0, "unit": ""} for v in df.columns}
        _, t_whatif = timed(lambda: twin.what_if(scm, fm, df[kpi], kpi, {levers[0]: 0.5}))
        _, t_fix = timed(lambda: twin.smallest_fix(scm, fm, df[kpi], kpi, levers, units))
        _, t_mon = timed(lambda: drift.window_stat(drift.standardised_residuals(scm, df), 200, 25))
        rows.append({"n_vars": n, "seed": seed, "pcmci_s": t_pcmci, "twin_fit_s": t_fit,
                     "what_if_ms": 1000 * t_whatif, "smallest_fix_s": t_fix,
                     "monitor_2000_steps_s": t_mon, "precision": s["precision"],
                     "recall": s["recall"], "true_links": len(truth), "found_links": s["n_found"],
                     "precision_fdr": s_fdr["precision"], "recall_fdr": s_fdr["recall"],
                     "found_links_fdr": s_fdr["n_found"]})
        print(rows[-1], flush=True)

tab = pd.DataFrame(rows).groupby("n_vars").mean(numeric_only=True).drop(columns="seed")
out = {"data": "SIMULATED random sparse lagged linear models",
       "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
       "python": platform.python_version(), "steps": T,
       "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
       "by_size": {int(k): {c: round(float(v), 4) for c, v in r.items()} for k, r in tab.iterrows()},
       "runs": rows}
(ROOT / "results" / OUT).write_text(json.dumps(out, indent=2))
print(json.dumps(out["by_size"], indent=2), "peak MB", out["peak_memory_mb"])
