"""Day 2: PCMCI discovery per regime, scored vs ground truth, with bootstrap
confidence and two baselines (lagged correlation, pairwise Granger).

All numbers here come from SIMULATED data. Writes results/discovery.json.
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

from causaltwin.baselines import granger_parents, lagged_correlation_parents  # noqa: E402
from causaltwin.discovery import (bootstrap_confidence, edge_set, parents_of,  # noqa: E402
                                  run_pcmci, score)

B = int(sys.argv[1]) if len(sys.argv) > 1 else 100
df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
truth = json.loads((ROOT / "data" / "truth.json").read_text())
V, kpi, decoy = truth["variables"], truth["kpi"], truth["decoy"]

out = {"data": "SIMULATED", "alpha": 0.01, "tau_max": 3, "bootstrap_samples": B, "regimes": []}
for reg in truth["regimes"]:
    seg = df[V].iloc[reg["t_start"]:reg["t_end"]]
    true_edges = {(e["source"], e["target"], e["lag"]) for e in reg["edges"] if not e["self_lag"]}

    t0 = time.perf_counter()
    res = run_pcmci(seg, tau_max=3, alpha=0.01, exogenous=truth["exogenous"])
    t_pcmci = time.perf_counter() - t0
    s = score(edge_set(res["edges"]), true_edges)

    t0 = time.perf_counter()
    conf = bootstrap_confidence(seg, tau_max=3, alpha=0.01, boot_samples=B, blocklength=10,
                                exogenous=truth["exogenous"])
    t_boot = time.perf_counter() - t0

    # Stable graph: edges found in >= 90% of bootstrap resamples (threshold fixed in
    # advance; 0.9 is tigramite's default confidence level).
    stable = {(e["source"], e["target"], e["lag"]) for e in conf
              if not e["self_lag"] and e["confidence"] >= 0.9}
    s_stable = score(stable, true_edges)

    corr = lagged_correlation_parents(seg, kpi)
    gr = granger_parents(seg, kpi)
    pc_par = parents_of(res["edges"], kpi)

    out["regimes"].append({
        "name": reg["name"], "t_start": reg["t_start"], "t_end": reg["t_end"],
        "pcmci_edges": [{k: v for k, v in e.items()} for e in res["edges"]],
        "pcmci_score": {**s, "false_positives": [list(x) for x in s["false_positives"]],
                        "false_negatives": [list(x) for x in s["false_negatives"]]},
        "bootstrap_confidence": conf,
        "stable_graph_score": {**s_stable,
                               "false_positives": [list(x) for x in s_stable["false_positives"]],
                               "false_negatives": [list(x) for x in s_stable["false_negatives"]]},
        "kpi_parents": {
            "truth": truth["true_causes_of_kpi"],
            "pcmci": pc_par,
            "lagged_corr": corr.loc[corr.flagged, "source"].tolist(),
            "granger": gr.loc[gr.flagged, "source"].tolist(),
        },
        "decoy_flagged": {
            "pcmci": decoy in pc_par,
            "lagged_corr": decoy in corr.loc[corr.flagged, "source"].tolist(),
            "granger": decoy in gr.loc[gr.flagged, "source"].tolist(),
        },
        "runtime_s": {"pcmci": round(t_pcmci, 2), "bootstrap": round(t_boot, 2)},
    })
    print(f"{reg['name']}: P={s['precision']:.2f} R={s['recall']:.2f} F1={s['f1']:.2f} "
          f"SHD={s['shd_summary']} | stable(>=0.9) P={s_stable['precision']:.2f} "
          f"R={s_stable['recall']:.2f} | KPI parents pcmci={pc_par} | decoy flagged: "
          f"{out['regimes'][-1]['decoy_flagged']} | pcmci {t_pcmci:.1f}s, bootstrap {t_boot:.1f}s")

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "discovery.json").write_text(json.dumps(out, indent=2))
