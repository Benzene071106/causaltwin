"""Plant-change alarm vs a per-sensor level monitor, plus the cumulative (CUSUM) alarm,
on the simulated plant. Protocol: docs/review-reruns-preregistration.md, parts B and C
(committed before the run). ALL DATA SIMULATED. Writes results/alarm_baselines.json.

Monitors (all thresholds = largest value seen on 50 never-changing machines, 4000-4049):
  twin_window   the twin's equation alarm used everywhere else (200-step window mean square)
  levels_window every sensor's level, standardised on the 1,500 training steps, same
                window statistic, alarm when ANY sensor crosses
  kpi_window    the KPI-only monitor used before
  twin_cusum    drift.cusum (k = 0.1) on every twin equation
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

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import stale_fix as sf  # noqa: E402
from causaltwin import drift, simulator  # noqa: E402
from stress_round3 import r2_half  # noqa: E402

V, KPI = sf.V, sf.kpi
MON = ("twin_window", "levels_window", "kpi_window", "twin_cusum")


def stats(seed, changes, change=sf.CHANGE, r2=sf.R2):
    cfg = simulator.SimConfig(seed=seed, T=max(sf.T, change + 1500),
                              regime_change_t=change if changes else 10**6, regimes=[sf.R1, r2])
    df = simulator.simulate(cfg)
    scm, _, _ = sf.learn(df.iloc[:sf.TRAIN])
    mon = df[V].iloc[sf.TRAIN:].reset_index(drop=True)
    z = drift.standardised_residuals(scm, mon)
    ref = df[V].iloc[:sf.TRAIN]
    lev = (mon - ref.mean()) / ref.std()
    return {"twin_window": drift.window_stat(z, sf.WINDOW, sf.STEP),
            "levels_window": drift.window_stat(lev, sf.WINDOW, sf.STEP),
            "kpi_window": drift.kpi_window_stat(mon[KPI], ref[KPI], sf.WINDOW, sf.STEP).to_frame(KPI),
            "twin_cusum": drift.cusum(z)}


def peak(seed):
    return {m: float(s.max().max()) for m, s in stats(seed, False).items()}


def run(seed, changes, thr, change, r2):
    out = {"seed": seed, "changes": changes}
    for m, s in stats(seed, changes, change, r2).items():
        al = drift.first_alarm(s, thr[m])
        out[m] = {"t": sf.TRAIN + al["t"] if al else None, "named": al["equation"] if al else None}
    return out


def summarise(res, change):
    ch = [r for r in res if r["changes"]]
    nc = [r for r in res if not r["changes"]]
    s = {}
    for m in MON:
        caught = [r for r in ch if r[m]["t"] is not None and r[m]["t"] >= change]
        d = [r[m]["t"] - change for r in caught]
        named = {}
        for r in caught:
            named[r[m]["named"]] = named.get(r[m]["named"], 0) + 1
        s[m] = {"caught": len(caught), "of": len(ch),
                "false_alarm_before_change": sum(r[m]["t"] is not None and r[m]["t"] < change for r in ch),
                "false_alarm_unchanged": sum(r[m]["t"] is not None for r in nc), "unchanged": len(nc),
                "delay_median": float(np.median(d)) if d else None,
                "named_first": dict(sorted(named.items(), key=lambda kv: -kv[1]))}
    return s


if __name__ == "__main__":
    t0 = time.perf_counter()
    cal = Parallel(n_jobs=-1)(delayed(peak)(s) for s in range(4000, 4050))
    thr = {m: max(c[m] for c in cal) for m in MON}
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "thresholds": thr, "results": {}}
    for name, (change, r2, ch_seeds, nc_seeds) in {
            "full-size change (stale_fix seeds)": (sf.CHANGE, sf.R2, range(3000, 3100), range(5000, 5100)),
            "half-size change (stress round 3 seeds)": (sf.CHANGE, r2_half(), range(8000, 8100), range(8500, 8600))}.items():
        jobs = [(s, True) for s in ch_seeds] + [(s, False) for s in nc_seeds]
        res = Parallel(n_jobs=-1)(delayed(run)(s, c, thr, change, r2) for s, c in jobs)
        out["results"][name] = summarise(res, change)
        print(name, json.dumps(out["results"][name]), flush=True)
    out["runtime_s"] = round(time.perf_counter() - t0, 1)
    (ROOT / "results" / "alarm_baselines.json").write_text(json.dumps(out, indent=2, default=float))
    print("runtime", out["runtime_s"])
