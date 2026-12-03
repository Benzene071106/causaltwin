"""Head-to-head evaluation: does the lever each method picks actually reduce failures?

Protocol (same for every method, fixed before the run):
  * 200 fresh simulated machines (seeds 1000-1199, never used before), 2,000 steps
    each, observational data only.
  * Each method sees the same data and picks ONE lever and a direction among the
    operator setpoints plus the decoy sensor (load, coolant_flow, spindle_speed,
    fan_current). The change size is fixed at 10% of the lever's nominal value, so
    methods differ only in *which* lever and *which way*.
  * The chosen change is applied in the simulator with the same random noise, and the
    real relative cut in failure probability is measured. Nobody grades their own
    homework: the simulator is the judge.
  * Methods:
      correlation - highest |lagged correlation| with the KPI, move against its sign
      granger     - smallest pairwise Granger p-value, direction from a lagged regression
      shap        - XGBoost failure classifier on lagged sensors, highest mean |SHAP|
                    lever, direction from the sign of its SHAP dependence
      causaltwin  - PCMCI graph (single run, no bootstrap, for speed) -> linear twin ->
                    lever and direction with the largest predicted cut
      random      - expected cut of a uniformly random lever and direction
      oracle      - best lever and direction, read from the simulator (upper bound)
  * Held-out regime: the same 200 seeds generated from regime 2 (degraded coolant,
    new spindle -> motor link). The method was not tuned on it.
  * Hidden confounder: regime 1 again, but ambient_temp is removed from what every
    method sees. This breaks PCMCI's no-hidden-confounder assumption on purpose.
Paired Wilcoxon signed-rank tests compare CausalTwin with each baseline.
ALL DATA SIMULATED. Writes results/head_to_head.json.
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
from scipy.stats import binomtest, wilcoxon  # noqa: E402

from causaltwin import simulator, twin  # noqa: E402
from causaltwin.baselines import (granger_parents, lagged_correlations,  # noqa: E402
                                  lagged_slope, shap_lever_ranking)
from causaltwin.discovery import parents_of, run_pcmci  # noqa: E402

truth = simulator.truth_dict()
V, kpi, decoy, units = truth["variables"], truth["kpi"], truth["decoy"], truth["units"]
CANDS = truth["actionable"] + [decoy]
PCT = 10.0
SEEDS = list(range(1000, 1200))
N = 2000
METHODS = ["correlation", "granger", "shap", "causaltwin", "random", "oracle"]


def make_cfg(seed: int, regime: int, n: int = N, noise: float = 1.0,
             nonlinear: bool = False, random_plant: bool = False) -> simulator.SimConfig:
    if random_plant:   # a different plant per seed (scripts/head_to_head_plants.py)
        p = simulator.random_plant(seed)
        r = p["r1"] if regime == 1 else p["r2"]
        return simulator.SimConfig(seed=seed, T=n, regime_change_t=n, regimes=[r, r], noise_sd=noise,
                                   nonlinear=nonlinear, fail_threshold=p["fail_threshold"],
                                   fail_scale=p["fail_scale"])
    r = simulator.BASE_EDGES if regime == 1 else simulator.regime2_edges()
    return simulator.SimConfig(seed=seed, T=n, regime_change_t=n, regimes=[r, r],
                               noise_sd=noise, nonlinear=nonlinear)


def real_cut(cfg, base, lever, sign, pct: float = PCT):
    d = twin.to_model_delta(lever, sign * pct, units)
    sim = simulator.simulate(cfg, shift={lever: d})
    w = slice(50, cfg.T)
    p0, p1 = base["fail_prob"].iloc[w].mean(), sim["fail_prob"].iloc[w].mean()
    return float((p0 - p1) / p0)


def episode(seed: int, regime: int, hide: tuple[str, ...] = (), n: int = N,
            noise: float = 1.0, pct: float = PCT, nonlinear: bool = False,
            random_plant: bool = False) -> dict:
    cfg = make_cfg(seed, regime, n, noise, nonlinear, random_plant)
    df = simulator.simulate(cfg)
    seen = [v for v in V if v not in hide]
    X = df[seen]
    exo = [v for v in truth["exogenous"] if v not in hide]
    # every lever x direction, measured in the simulator once (used by oracle/random
    # and to score whatever each method picks)
    cut = {(v, s): real_cut(cfg, df, v, s, pct) for v in CANDS for s in (-1, 1)}
    picks = {}

    # correlation: strongest lagged correlation, move against it
    lc = lagged_correlations(X, kpi)
    lc = lc[lc.source.isin(CANDS)]
    best = lc.loc[lc["corr"].abs().idxmax()]
    picks["correlation"] = (best.source, -int(np.sign(best["corr"])))

    # granger: smallest pairwise p-value among levers, direction from lagged regression
    g = granger_parents(X, kpi)
    g = g[g.source.isin(CANDS)].sort_values("min_p")
    lev = g.source.iloc[0]
    picks["granger"] = (lev, -int(np.sign(lagged_slope(X, lev, kpi))))

    # shap: what a typical predictive-maintenance dashboard would point at
    rank = shap_lever_ranking(df, seen, CANDS, failure_col="failure", seed=seed)
    picks["shap"] = (rank[0]["lever"], -rank[0]["direction"])

    # causaltwin: discovered graph -> twin -> largest predicted cut
    res = run_pcmci(X, tau_max=3, alpha=0.01, exogenous=exo)
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(X, edges)
    fm = twin.fit_failure(df[kpi], df["failure"])
    pred = {(v, s): twin.what_if(scm, fm, df[kpi], kpi,
                                 {v: twin.to_model_delta(v, s * pct, units)})["rel_reduction"]
            for v in CANDS for s in (-1, 1)}
    picks["causaltwin"] = max(pred, key=pred.get)
    picks["oracle"] = max(cut, key=cut.get)

    out = {"seed": seed, "regime": regime, "hidden": list(hide), "failures": int(df["failure"].sum()),
           "base_fail_prob": float(df["fail_prob"].iloc[50:].mean()),
           "causaltwin_kpi_parents": parents_of(res["edges"], kpi),
           "causaltwin_predicted_cut": float(pred[picks["causaltwin"]])}
    for m, (v, s) in picks.items():
        out[m] = {"lever": v, "direction": int(s), "real_cut": cut[(v, s)]}
    out["random"] = {"lever": "any", "direction": 0, "real_cut": float(np.mean(list(cut.values())))}
    return out


def summarise(eps: list[dict]) -> dict:
    s = {"episodes": len(eps)}
    ct = np.array([e["causaltwin"]["real_cut"] for e in eps])
    for m in METHODS:
        c = np.array([e[m]["real_cut"] for e in eps])
        row = {"mean_real_cut_pct": round(100 * float(c.mean()), 1),
               "median_real_cut_pct": round(100 * float(np.median(c)), 1),
               "worse_than_doing_nothing": int((c < -1e-9).sum())}
        if m != "random":
            row["picked_decoy"] = sum(e[m]["lever"] == decoy for e in eps)
            row["matched_oracle"] = sum((e[m]["lever"], e[m]["direction"]) ==
                                        (e["oracle"]["lever"], e["oracle"]["direction"])
                                        for e in eps)
            levers = {}
            for e in eps:
                key = f'{"-" if e[m]["direction"] < 0 else "+"}{e[m]["lever"]}'
                levers[key] = levers.get(key, 0) + 1
            row["levers_picked"] = dict(sorted(levers.items(), key=lambda kv: -kv[1]))
        if m not in ("causaltwin", "oracle"):
            diff = ct - c
            wins, losses = int((diff > 1e-9).sum()), int((diff < -1e-9).sum())
            row["causaltwin_better_worse_tied"] = [wins, losses, len(eps) - wins - losses]
            row["causaltwin_minus_this_mean_pts"] = round(100 * float(diff.mean()), 1)
            nz = diff[np.abs(diff) > 1e-9]
            row["wilcoxon_p"] = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else None
            row["sign_test_p"] = (float(binomtest(wins, wins + losses).pvalue)
                                  if wins + losses else None)
        s[m] = row
    pc = np.array([e["causaltwin_predicted_cut"] for e in eps])
    s["causaltwin_prediction_abs_error_pts_mean"] = round(100 * float(np.abs(pc - ct).mean()), 1)
    s["causaltwin_decoy_in_kpi_parents"] = sum(decoy in e["causaltwin_kpi_parents"] for e in eps)
    return s


if __name__ == "__main__":
    t0 = time.perf_counter()
    conds = {"regime 1 (method built here)": (1, ()),
             "regime 2 (held out)": (2, ()),
             "regime 1, confounder hidden": (1, ("ambient_temp",))}
    jobs = [(name, s, r, hide) for name, (r, hide) in conds.items() for s in SEEDS]
    eps = Parallel(n_jobs=-1, verbose=0)(delayed(episode)(s, r, hide) for _, s, r, hide in jobs)
    for (name, *_), e in zip(jobs, eps):
        e["condition"] = name
    summary = {name: summarise([e for e in eps if e["condition"] == name]) for name in conds}
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "change_size_pct": PCT,
           "levers": CANDS, "seeds": [SEEDS[0], SEEDS[-1]],
           "runtime_s": round(time.perf_counter() - t0, 1), "summary": summary, "episodes": eps}
    (ROOT / "results" / "head_to_head.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
    print("runtime", out["runtime_s"])
