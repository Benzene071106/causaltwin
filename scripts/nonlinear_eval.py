"""Does the nonlinear twin option help where the plant bends, and stay out of the way
where it does not?

50 fresh machines per plant type (seeds 24000-24049), 2,000 steps, graph discovered by
PCMCI. Plant types: linear (the default simulator) and nonlinear (the two causes of
bearing stress act through a saturating tanh curve, as in stress round 3).
For each machine and each lever, a 10% and a 20% change in the helpful direction is
predicted by the linear twin and by the nonlinear option, and judged by the simulator
with the same noise. Also recorded: which equations the option declares bent.
ALL DATA SIMULATED. Writes results/nonlinear_eval.json.
"""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from causaltwin import nonlinear as nl  # noqa: E402
from causaltwin import simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

T = simulator.truth_dict()
V, K, U, ACT = T["variables"], T["kpi"], T["units"], T["actionable"]
SEEDS = list(range(24000, 24050))
SIGN = {"load": -1, "coolant_flow": 1, "spindle_speed": -1}


def machine(seed, nonlinear):
    r = simulator.BASE_EDGES
    cfg = simulator.SimConfig(seed=seed, T=2000, regime_change_t=2000, regimes=[r, r], nonlinear=nonlinear)
    df = simulator.simulate(cfg)
    res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=T["exogenous"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(df[V], edges)
    fm = twin.fit_failure(df[K], df["failure"])
    m = nl.fit(df[V], edges)
    p0 = df["fail_prob"].iloc[50:].mean()
    rows = []
    shifts = [(v, SIGN[v] * pct) for v in ACT for pct in (10.0, 20.0)]
    nlr = nl.what_if_batch(m, fm, df, K, [{v: twin.to_model_delta(v, p, U)} for v, p in shifts])
    for (v, p), r_nl in zip(shifts, nlr):
        d = twin.to_model_delta(v, p, U)
        sim = simulator.simulate(cfg, shift={v: d})
        real = float((p0 - sim["fail_prob"].iloc[50:].mean()) / p0)
        lin = twin.what_if(scm, fm, df[K], K, {v: d})["rel_reduction"]
        rows.append({"lever": v, "pct": p, "real": real, "linear": lin, "nonlinear": r_nl["rel_reduction"]})
    return {"seed": seed, "plant": "nonlinear" if nonlinear else "linear", "bent": m.bent(), "checks": rows}


def summarise(ms):
    out = {"machines": len(ms),
           "declared_bent": {v: sum(v in m["bent"] for m in ms) for v in V},
           "kpi_equation_declared_bent": sum(K in m["bent"] for m in ms)}
    for pct in (10.0, 20.0):
        c = [x for m in ms for x in m["checks"] if x["pct"] * (1 if x["pct"] > 0 else -1) == pct]
        el = np.array([abs(x["linear"] - x["real"]) for x in c])
        en = np.array([abs(x["nonlinear"] - x["real"]) for x in c])
        out[f"change_{int(pct)}pct"] = {
            "checks": len(c),
            "linear_abs_error_pts_mean": round(100 * float(el.mean()), 2),
            "nonlinear_abs_error_pts_mean": round(100 * float(en.mean()), 2),
            "linear_abs_error_pts_p90": round(100 * float(np.quantile(el, 0.9)), 2),
            "nonlinear_abs_error_pts_p90": round(100 * float(np.quantile(en, 0.9)), 2),
            "nonlinear_better_worse": [int((en < el - 1e-9).sum()), int((en > el + 1e-9).sum())]}
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    jobs = [(s, nlp) for nlp in (False, True) for s in SEEDS]
    ms = Parallel(n_jobs=-1)(delayed(machine)(s, nlp) for s, nlp in jobs)
    summary = {p: summarise([m for m in ms if m["plant"] == p]) for p in ("linear", "nonlinear")}
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "seeds": [SEEDS[0], SEEDS[-1]],
           "runtime_s": round(time.perf_counter() - t0, 1), "summary": summary, "machines": ms}
    (ROOT / "results" / "nonlinear_eval.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
