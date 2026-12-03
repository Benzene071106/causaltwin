"""Checking fixes on logged data, without the simulator: does it work, and does it know
when it cannot?

50 fresh simulated machines (seeds 23000-23049), 3,000 steps each, graph discovered
by PCMCI. Three situations per machine and lever (load, coolant flow, spindle speed):

  logged     - operators moved every setpoint every 150-300 steps (logged history).
               The log estimate should agree with the twin ("verified").
  no moves   - setpoints only drift naturally; nobody ever moved them on purpose.
               The check should say "logs cannot tell" and size an experiment.
  stale twin - the twin was learned BEFORE the plant changed (regime 1), the logs come
               from AFTER (regime 2: coolant lost half its effect, spindle now heats the
               motor). The check should flag the levers whose effect changed.
Ground truth for "should agree" is the effect in the true graph of the logged regime.
ALL DATA SIMULATED. Writes results/logcheck_eval.json.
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

from causaltwin import logcheck, simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

T = simulator.truth_dict()
V, K, U, ACT = T["variables"], T["kpi"], T["units"], T["actionable"]
SEEDS = list(range(23000, 23050))
N = 3000
PCT = {"load": -10.0, "coolant_flow": 12.0, "spindle_speed": -13.0}


def operator_moves(seed, n=N):
    """Logged operating history: each setpoint is moved to a new level every 150-300 steps."""
    rng = np.random.default_rng(seed + 99)
    ex = {}
    for v in ACT:
        a, t, lvl = np.zeros(n), 0, 0.0
        while t < n:
            d = int(rng.integers(150, 300))
            lvl = (float(rng.choice([-1, 1]) * 1.5 * rng.uniform(0.6, 1.0))
                   if lvl == 0 or rng.random() < 0.5 else 0.0)
            a[t:t + d] = lvl
            t += d
        ex[v] = a
    return ex


def cfg(seed, regime):
    r = simulator.BASE_EDGES if regime == 1 else simulator.regime2_edges()
    return simulator.SimConfig(seed=seed, T=N, regime_change_t=N, regimes=[r, r])


def fitted(df):
    res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=T["exogenous"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    return edges, twin.fit_scm(df[V], edges), twin.fit_failure(df[K], df["failure"])


def true_effects(regime):
    r = T["regimes"][regime - 1]["edges"]
    df = simulator.simulate(cfg(7, regime))
    scm = twin.fit_scm(df[V], [(e["source"], e["target"], e["lag"]) for e in r])
    return {v: twin.total_effect(scm, v, K) for v in ACT}


def run(df, edges, scm, fm):
    out = {}
    for v in ACT:
        cov = ["ambient_temp"] + [a for a in ACT if a != v]
        r = logcheck.check_fix(df, scm, fm, K, v, PCT[v], U, cov,
                               twin_se=logcheck.twin_effect_se(df[V], edges, v, K))
        out[v] = {"verdict": r["verdict"], "n_events": r["n_events"],
                  "log_effect": r["log_effect"], "twin_effect": r["twin_effect"],
                  "has_experiment": bool(r.get("experiment"))}
    return out


def machine(seed):
    d_log = simulator.simulate(cfg(seed, 1), exog=operator_moves(seed))
    e, s, f = fitted(d_log)
    d_none = simulator.simulate(cfg(seed, 1))
    e2, s2, f2 = fitted(d_none)
    d_after = simulator.simulate(cfg(seed, 2), exog=operator_moves(seed))
    _, _, f3 = fitted(d_after)
    return {"seed": seed, "logged": run(d_log, e, s, f), "no_moves": run(d_none, e2, s2, f2),
            # stale twin: graph and SCM from BEFORE the change, logs from AFTER
            "stale_twin": run(d_after, e, s, f3)}


if __name__ == "__main__":
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=-1)(delayed(machine)(s) for s in SEEDS)
    tr1, tr2 = true_effects(1), true_effects(2)
    changed = [v for v in ACT if abs(tr2[v] - tr1[v]) / abs(tr1[v]) > 0.2]

    def count(cond, v, verdict):
        return sum(r[cond][v]["verdict"] == verdict for r in rows)

    summary = {"machines": len(rows), "levers": ACT,
               "true_effect_regime1": tr1, "true_effect_regime2": tr2, "levers_changed_by_plant_change": changed}
    for cond in ("logged", "no_moves", "stale_twin"):
        summary[cond] = {v: {k: count(cond, v, k) for k in ("verified", "logs disagree", "logs cannot tell")}
                         for v in ACT}
    lg = [r["logged"][v] for r in rows for v in ACT if np.isfinite(r["logged"][v]["log_effect"])]
    summary["logged_log_over_true_effect_median"] = {
        v: round(float(np.median([r["logged"][v]["log_effect"] / tr1[v] for r in rows
                                  if np.isfinite(r["logged"][v]["log_effect"])])), 2) for v in ACT}
    summary["no_moves_cannot_tell_with_experiment"] = sum(
        r["no_moves"][v]["verdict"] == "logs cannot tell" and r["no_moves"][v]["has_experiment"]
        for r in rows for v in ACT)
    summary["stale_twin_flagged_changed_levers"] = sum(
        r["stale_twin"][v]["verdict"] != "verified" for r in rows for v in changed)
    summary["stale_twin_changed_lever_checks"] = len(rows) * len(changed)
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "seeds": [SEEDS[0], SEEDS[-1]],
           "runtime_s": round(time.perf_counter() - t0, 1), "summary": summary, "machines": rows}
    (ROOT / "results" / "logcheck_eval.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
