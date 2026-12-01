"""Stale-fix alarm (SIMULATED): when the plant changes, does CausalTwin notice, say
where, and replace a fix that no longer works?

Protocol, fixed before the run:
  * Twin learned on steps 0-1500 (regime 1); its smallest fix (target: halve failures)
    is deployed. Monitoring starts at 1500. The plant changes at 2000 (regime 2: the
    coolant loses half its effect, spindle speed starts heating the motor).
  * Alarm threshold: calibrated on 50 machines that never change (seeds 4000-4049): the
    largest statistic seen in 2,000 monitored steps on any of them. Then evaluated on
    100 new changing machines (seeds 3000-3099) and 100 new unchanged ones (5000-5099).
  * Baseline monitor: the KPI's own trailing-window mean square, calibrated the same way.
  * After an alarm, the twin is re-learned from the 800 steps that follow it and re-plans
    the fix. Old and new fixes are both applied to the changed machine's simulator.
Writes results/stale_fix.json."""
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

from causaltwin import drift, simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

truth = simulator.truth_dict()
V, kpi, units, decoy = truth["variables"], truth["kpi"], truth["units"], truth["decoy"]
CANDS = truth["actionable"] + [decoy]
TRAIN, CHANGE, T, REFIT = 1500, 2000, 3500, 800
WINDOW, STEP = 200, 25
R1, R2 = simulator.BASE_EDGES, simulator.regime2_edges()


def learn(df):
    res = run_pcmci(df[V], tau_max=3, alpha=0.01, exogenous=truth["exogenous"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(df[V], edges)
    fm = twin.fit_failure(df[kpi], df["failure"])
    rec = twin.smallest_fix(scm, fm, df[kpi], kpi, CANDS, units)
    return scm, fm, rec


def monitor(seed, changes: bool, change: int = CHANGE, r2=R2):
    cfg = simulator.SimConfig(seed=seed, T=max(T, change + 1500),
                              regime_change_t=change if changes else 10**6, regimes=[R1, r2])
    df = simulator.simulate(cfg)
    scm, fm, rec = learn(df.iloc[:TRAIN])
    z = drift.standardised_residuals(scm, df[V].iloc[TRAIN:].reset_index(drop=True))
    st = drift.window_stat(z, WINDOW, STEP)
    ks = drift.kpi_window_stat(df[kpi].iloc[TRAIN:].reset_index(drop=True),
                               df[kpi].iloc[:TRAIN], WINDOW, STEP)
    return df, scm, fm, rec, st, ks


def calib(seed):
    _, _, _, _, st, ks = monitor(seed, False)
    return float(st.max().max()), float(ks.max())


def real_cut_r2(seed, var, pct, r2=R2):
    cfg = simulator.SimConfig(seed=seed, T=2000, regime_change_t=10**6, regimes=[r2, r2])
    base = simulator.simulate(cfg)
    sim = simulator.simulate(cfg, shift={var: twin.to_model_delta(var, pct, units)})
    p0 = base["fail_prob"].iloc[50:].mean()
    return float((p0 - sim["fail_prob"].iloc[50:].mean()) / p0)


def evaluate(seed, changes, thr, kthr, change: int = CHANGE, r2=R2):
    df, scm, fm, rec, st, ks = monitor(seed, changes, change, r2)
    fix = next((r for r in rec if r["fix"]), None)
    al = drift.first_alarm(st, thr)
    k_over = ks[ks > kthr]
    out = {"seed": seed, "changes": changes,
           "alarm_t": TRAIN + al["t"] if al else None,
           "alarm_equation": al["equation"] if al else None,
           "alarm_ranking": al["ranking"][:3] if al else None,
           "kpi_alarm_t": TRAIN + int(k_over.index[0]) if len(k_over) else None}
    if not changes:
        return out
    out["old_fix"] = {"variable": fix["variable"], "pct": fix["fix"]["pct"],
                      "predicted": fix["fix"]["rel_reduction"],
                      "real_cut_after_change": real_cut_r2(seed, fix["variable"], fix["fix"]["pct"], r2)}
    if al and out["alarm_t"] >= change:
        a = out["alarm_t"] + 1
        post = df.iloc[a:a + REFIT]
        scm2, fm2, rec2 = learn(post)
        nf = next((r for r in rec2 if r["fix"]), None)
        # every fix the old twin offered: is it still good, and which twin knows?
        out["old_options"] = []
        for r in rec:
            if not r["fix"]:
                continue
            v, pct = r["variable"], r["fix"]["pct"]
            d = {v: twin.to_model_delta(v, pct, units)}
            out["old_options"].append({
                "variable": v, "pct": pct, "old_twin_predicted": r["fix"]["rel_reduction"],
                "new_twin_predicted": twin.what_if(scm2, fm2, post[kpi], kpi, d)["rel_reduction"],
                "real_cut_after_change": real_cut_r2(seed, v, pct, r2)})
        if nf:
            out["new_fix"] = {"variable": nf["variable"], "pct": nf["fix"]["pct"],
                              "predicted": nf["fix"]["rel_reduction"],
                              "real_cut_after_change": real_cut_r2(seed, nf["variable"], nf["fix"]["pct"], r2)}
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    cal = Parallel(n_jobs=-1)(delayed(calib)(s) for s in range(4000, 4050))
    thr = max(c[0] for c in cal)
    kthr = max(c[1] for c in cal)
    jobs = [(s, True) for s in range(3000, 3100)] + [(s, False) for s in range(5000, 5100)]
    res = Parallel(n_jobs=-1)(delayed(evaluate)(s, c, thr, kthr) for s, c in jobs)
    ch = [r for r in res if r["changes"]]
    nc = [r for r in res if not r["changes"]]

    def delays(key):
        d = [r[key] - CHANGE for r in ch if r[key] is not None and r[key] >= CHANGE]
        return d

    dd, kd = delays("alarm_t"), delays("kpi_alarm_t")
    eqs = {}
    for r in ch:
        if r["alarm_equation"]:
            eqs[r["alarm_equation"]] = eqs.get(r["alarm_equation"], 0) + 1
    old = np.array([r["old_fix"]["real_cut_after_change"] for r in ch])
    newr = [r for r in ch if "new_fix" in r]
    summary = {
        "threshold_twin": thr, "threshold_kpi": kthr,
        "changing_machines": len(ch), "unchanged_machines": len(nc),
        "twin_alarm": {"detected_after_change": len(dd),
                       "false_alarm_before_change": sum(r["alarm_t"] is not None and r["alarm_t"] < CHANGE for r in ch),
                       "false_alarm_unchanged_machines": sum(r["alarm_t"] is not None for r in nc),
                       "delay_steps_median": float(np.median(dd)) if dd else None,
                       "delay_steps_p90": float(np.percentile(dd, 90)) if dd else None,
                       "missed": len(ch) - len(dd) - sum(r["alarm_t"] is not None and r["alarm_t"] < CHANGE for r in ch)},
        "kpi_alarm": {"detected_after_change": len(kd),
                      "false_alarm_before_change": sum(r["kpi_alarm_t"] is not None and r["kpi_alarm_t"] < CHANGE for r in ch),
                      "false_alarm_unchanged_machines": sum(r["kpi_alarm_t"] is not None for r in nc),
                      "delay_steps_median": float(np.median(kd)) if kd else None,
                      "missed": len(ch) - len(kd) - sum(r["kpi_alarm_t"] is not None and r["kpi_alarm_t"] < CHANGE for r in ch)},
        "equation_blamed": eqs,
        "old_fix_levers": {v: sum(r["old_fix"]["variable"] == v for r in ch) for v in CANDS},
        "old_fix_real_cut_after_change_pct_mean": round(100 * float(old.mean()), 1),
        "old_fix_below_40pct": int((old < 0.4).sum()),
        "refit_done": len(newr),
        "new_fix_levers": {v: sum(r["new_fix"]["variable"] == v for r in newr) for v in CANDS},
        "new_fix_real_cut_pct_mean": round(100 * float(np.mean([r["new_fix"]["real_cut_after_change"] for r in newr])), 1) if newr else None,
        "new_fix_abs_gap_to_target_pts_mean": round(100 * float(np.mean([abs(r["new_fix"]["real_cut_after_change"] - 0.5) for r in newr])), 1) if newr else None,
        "old_fix_abs_gap_to_target_pts_mean": round(100 * float(np.mean(np.abs(old - 0.5))), 1),
        "old_options_checked": len(opts := [o for r in newr for o in r.get("old_options", [])]),
        "old_options_stale_real_below_40pct": sum(o["real_cut_after_change"] < 0.4 for o in opts),
        "old_twin_abs_error_on_old_options_pts": round(100 * float(np.mean([abs(o["old_twin_predicted"] - o["real_cut_after_change"]) for o in opts])), 1) if opts else None,
        "new_twin_abs_error_on_old_options_pts": round(100 * float(np.mean([abs(o["new_twin_predicted"] - o["real_cut_after_change"]) for o in opts])), 1) if opts else None,
        "stale_options_flagged_by_new_twin": sum(o["real_cut_after_change"] < 0.4 and o["new_twin_predicted"] < 0.4 for o in opts),
        "fresh_options_wrongly_flagged": sum(o["real_cut_after_change"] >= 0.4 and o["new_twin_predicted"] < 0.4 for o in opts),
        "by_lever": {v: {"real_cut_after_change_pct_mean": round(100 * float(np.mean([o["real_cut_after_change"] for o in opts if o["variable"] == v])), 1),
                         "old_twin_said_pct_mean": round(100 * float(np.mean([o["old_twin_predicted"] for o in opts if o["variable"] == v])), 1),
                         "new_twin_says_pct_mean": round(100 * float(np.mean([o["new_twin_predicted"] for o in opts if o["variable"] == v])), 1),
                         "pct_change_mean": round(float(np.mean([o["pct"] for o in opts if o["variable"] == v])), 1)}
                     for v in CANDS if any(o["variable"] == v for o in opts)},
        "old_fix_pct_mean_abs": round(float(np.mean([abs(r["old_fix"]["pct"]) for r in ch])), 1),
        "new_fix_pct_mean_abs": round(float(np.mean([abs(r["new_fix"]["pct"]) for r in newr])), 1) if newr else None,
        "new_closer_than_old": sum(abs(r["new_fix"]["real_cut_after_change"] - 0.5) < abs(r["old_fix"]["real_cut_after_change"] - 0.5) for r in newr),
    }
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "summary": summary,
           "runtime_s": round(time.perf_counter() - t0, 1), "runs": res}
    (ROOT / "results" / "stale_fix.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
    print("runtime", out["runtime_s"])
