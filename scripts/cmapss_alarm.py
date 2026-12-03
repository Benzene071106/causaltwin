"""Plant-change alarm on NASA C-MAPSS FD001 (real benchmark data we did not generate).

Protocol (fixed before the run):
  * Engines 1-50: learning set. Discovery (PCMCI+, ParCorr, tau_max 1, alpha 0.01) and
    the structural equations use only the first 30% of each engine's life (healthy).
    Engines differ slightly from new (build tolerances), so every engine is
    calibrated on its own first 30 cycles: each equation's error and each raw
    sensor is re-centred on its mean over those cycles (commissioning). Alarm
    thresholds = 99.5th percentile of each 15-cycle window statistic over the
    healthy cycles of engines 1-50 after that. Same for the raw-sensor baseline.
  * Engines 51-100: test set, never used for fitting or thresholds.
  * An alarm needs 3 consecutive cycles above threshold. Reported per test engine:
    cycles between the alarm and failure (lead time), whether it fired in the healthy
    first 30% (false alarm), and which sensor equation crossed first.
Writes results/cmapss.json.
"""
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from causaltwin import cmapss  # noqa: E402
from causaltwin.tep import MechanismModel, discover  # noqa: E402

W, K, Q, C, FA_MAX = 15, 3, 0.995, 30, 2


def main():
    t0 = time.perf_counter()
    df = cmapss.load(ROOT / "data" / "cmapss" / "train_FD001.txt")
    learn, test = df[df.unit <= 50], df[df.unit > 50]
    h = cmapss.healthy(learn)
    z = cmapss.standardiser(h)
    Hs = cmapss.stack(h, z)
    cache = ROOT / "results" / "cmapss_links.json"
    if cache.exists():
        links = json.loads(cache.read_text())
    else:
        links = discover(Hs, tau_max=1, alpha=0.01)
        cache.write_text(json.dumps(links))
    model = MechanismModel(Hs, links)
    with_eq = [v for v in cmapss.SENSORS if any(t == v for _, t, _ in model.edges)]

    def stats(g):
        zz = z(g).reset_index(drop=True)
        res = model.residual_z(zz)[with_eq]
        res = res - res.iloc[:C].mean()                # commissioning: this engine's own offset
        raw = zz[cmapss.SENSORS] - zz[cmapss.SENSORS].iloc[:C].mean()
        return cmapss.window_stat(res, W), cmapss.window_stat(raw, W)

    cal_eq, cal_raw = [], []
    for u, g in h.groupby("unit"):
        a, b = stats(learn[learn.unit == u].reset_index(drop=True))
        n_h = len(g)
        a, b = a.iloc[:n_h], b.iloc[:n_h]
        cal_eq.append(a.iloc[C:].dropna())
        cal_raw.append(b.iloc[C:].dropna())
    import pandas as pd
    thr_eq = pd.concat(cal_eq).quantile(Q)
    thr_raw = pd.concat(cal_raw).quantile(Q)

    # Many equations x many cycles = many chances for a false alarm. Raise each monitor's
    # thresholds by the smallest common factor that keeps false alarms in the healthy
    # part to at most FA_MAX of the 50 LEARNING engines, so both monitors are compared
    # at the same false-alarm rate (test engines are not used for this).
    def fa_count(cal, thr):
        return sum(np.isfinite(cmapss.first_alarm(c, thr, K)[0]) for c in cal)

    def calibrate(cal, thr):
        for f in np.arange(1.0, 20.0, 0.05):
            if fa_count(cal, thr * f) <= FA_MAX:
                return thr * f, float(f)
        return thr * 20.0, 20.0

    thr_eq, f_eq = calibrate(cal_eq, thr_eq)
    thr_raw, f_raw = calibrate(cal_raw, thr_raw)

    rows = []
    for u, g in test.groupby("unit"):
        g = g.reset_index(drop=True)
        a, b = stats(g)
        life = int(g["life"].iloc[0])
        healthy_end = int(np.ceil(0.3 * life))
        a.iloc[:C] = np.nan                            # no alarms during commissioning
        b.iloc[:C] = np.nan
        ia, ea = cmapss.first_alarm(a, thr_eq, K)
        ib, eb = cmapss.first_alarm(b, thr_raw, K)
        rows.append({"unit": int(u), "life": life,
                     "twin_alarm_cycle": None if np.isinf(ia) else int(ia) + 1,
                     "twin_lead": None if np.isinf(ia) else life - (int(ia) + 1),
                     "twin_false": bool(ia < healthy_end), "twin_first_equation": ea,
                     "raw_alarm_cycle": None if np.isinf(ib) else int(ib) + 1,
                     "raw_lead": None if np.isinf(ib) else life - (int(ib) + 1),
                     "raw_false": bool(ib < healthy_end), "raw_first_sensor": eb})

    def summ(prefix, first_key):
        leads = [r[f"{prefix}_lead"] for r in rows if r[f"{prefix}_lead"] is not None and not r[f"{prefix}_false"]]
        firsts = Counter(r[first_key] for r in rows if r[first_key] and not r[f"{prefix}_false"])
        return {"caught_before_failure": len(leads), "false_alarm_in_healthy_30pct": sum(r[f"{prefix}_false"] for r in rows),
                "missed": sum(r[f"{prefix}_lead"] is None for r in rows),
                "lead_cycles_median": float(np.median(leads)) if leads else None,
                "lead_cycles_p10": float(np.quantile(leads, 0.1)) if leads else None,
                "first_named": dict(firsts.most_common()),
                "first_named_is_hpc_sensor": sum(n for k, n in firsts.items() if k in cmapss.HPC)}

    edges = [{"source": s, "target": t, "lag": lag} for s, t, lag in model.edges if s != t]
    out = {"data": "NASA C-MAPSS FD001 (train_FD001.txt), engines 51-100 held out",
           "protocol": __doc__.strip(), "sensor_names": cmapss.NAMES, "hpc_sensors": sorted(cmapss.HPC),
           "threshold_factor": {"causal_equations": f_eq, "raw_sensors": f_raw},
           "n_links": len(edges), "links": edges, "equations": with_eq,
           "summary": {"engines": len(rows), "causal_equation_alarm": summ("twin", "twin_first_equation"),
                       "raw_sensor_monitor": summ("raw", "raw_first_sensor")},
           "engines": rows, "runtime_s": round(time.perf_counter() - t0, 1)}
    (ROOT / "results" / "cmapss.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out["summary"], indent=2), "links", len(edges), "runtime", out["runtime_s"])


if __name__ == "__main__":
    main()
