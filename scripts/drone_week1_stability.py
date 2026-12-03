"""Week 1 of the drone plan: is the PCMCI graph stable across healthy flights?

Protocol: docs/drone-preregistration.md, part 1 (committed before any RflyMAD log was
opened). Usage:

    python scripts/drone_week1_stability.py <folder with healthy .ulg files> [--n 10]

Picks n flights at random (seed 0) from the folder, loads each with
causaltwin.drone.ulog.load_ulog at 10 Hz, runs PCMCI (ParCorr, tau_max 5, alpha 0.01) per
flight, and counts in how many flights each link appears. Writes
results/drone_week1_stability.json. The kill rule is read from the pre-registration, not
tuned here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltwin.discovery import run_pcmci  # noqa: E402
from causaltwin.drone.ulog import load_ulog  # noqa: E402

TAU_MAX, ALPHA, HZ, SEED = 5, 0.01, 10.0, 0
STABLE_IN, SEEN_IN, KILL_BELOW = 8, 2, 0.5  # fixed in docs/drone-preregistration.md


def stability(counts: Counter, n: int) -> dict:
    stable = sorted(k for k, c in counts.items() if c >= STABLE_IN * n / 10)
    seen = sorted(k for k, c in counts.items() if c >= SEEN_IN * n / 10)
    s = len(stable) / len(seen) if seen else 0.0
    return {"stable": [list(map(str, k)) for k in stable], "n_stable": len(stable),
            "n_seen_twice": len(seen), "S": round(s, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="results/drone_week1_stability.json")
    a = ap.parse_args()

    files = sorted(Path(a.folder).rglob("*.ulg"))
    if len(files) < a.n:
        sys.exit(f"need {a.n} .ulg files, found {len(files)} in {a.folder}")
    pick = [files[i] for i in sorted(np.random.default_rng(SEED).choice(len(files), a.n, replace=False))]

    lagged, summary, flights = Counter(), Counter(), []
    for f in pick:
        r = load_ulog(str(f), hz=HZ)
        df = r["frame"].dropna()
        const = [c for c in df if df[c].std() < 1e-9]
        df = df.drop(columns=const)
        df = (df - df.mean()) / df.std()
        t = time.perf_counter()
        res = run_pcmci(df, tau_max=TAU_MAX, alpha=ALPHA)
        edges = {(e["source"], e["target"], e["lag"]) for e in res["edges"] if not e["self_lag"]}
        lagged.update(edges)
        summary.update({(s, tg) for s, tg, _ in edges})
        flights.append({"file": f.name, "rows": len(df), "seconds": round(len(df) / HZ, 1),
                        "dropped_constant": const, "missing": r["missing"],
                        "n_links": len(edges), "pcmci_s": round(time.perf_counter() - t, 1)})
        print(f"{f.name}: {len(df)} rows, {len(edges)} links", flush=True)

    summ = stability(summary, a.n)
    out = {
        "data": "RflyMAD healthy flights (see docs/drone-preregistration.md for which subset)",
        "protocol": "docs/drone-preregistration.md part 1",
        "settings": {"hz": HZ, "tau_max": TAU_MAX, "alpha": ALPHA, "seed": SEED, "n": a.n,
                     "stable_in": STABLE_IN, "seen_in": SEEN_IN, "kill_below": KILL_BELOW},
        "flights": flights,
        "summary_graph": summ,
        "lagged_graph": stability(lagged, a.n),
        "verdict": "continue" if summ["S"] >= KILL_BELOW else "kill: graph unstable",
    }
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("summary_graph", "verdict")}, indent=2)[:2000])


if __name__ == "__main__":
    main()
