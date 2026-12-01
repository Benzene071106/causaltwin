"""Does choosing *which* experiment to run matter? (SIMULATED)

Setting: the confounder (ambient temperature) is hidden, so the twin's effect sizes are
biased and its smallest fix undershoots the 50% target (head-to-head: 17-pt size error).
The plant allows experiments in rounds of 600 steps (10 switchback cycles of 2 x 30
steps). After each round the twin updates its belief about the tested lever and
re-plans the smallest fix, which is applied to the machine's simulator to measure the
real cut. Four ways to spend the same budget:
  decision-focused (CausalTwin) - test the lever the fix is currently built on until its
                                   effect is precise (next_lever), then the runner-up
  round-robin                   - test load, coolant, spindle, fan in turn
  random                        - a random lever each round
  no experiments                - the twin as learned from history
Fixed before the run: prior sd of each effect = 50% of the twin's estimate (the
head-to-head showed biases of that order with a hidden confounder), test change 15% in
the direction the twin says lowers risk, 10 rounds, 50 machines (seeds 2000-2049).
Writes results/experiment_curve.json."""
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
from scipy.stats import wilcoxon  # noqa: E402

from causaltwin import experiment as ex  # noqa: E402
from causaltwin import simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

truth = simulator.truth_dict()
kpi, units, hidden, decoy = truth["kpi"], truth["units"], truth["confounder"], truth["decoy"]
V = [v for v in truth["variables"] if v != hidden]
CANDS = truth["actionable"] + [decoy]
N, BLOCK, SETTLE, CYCLES, ROUNDS, TEST_PCT, PRIOR_REL_SD = 2000, 30, 15, 10, 10, 15.0, 0.5
TARGET = 0.5
SEEDS = list(range(2000, 2050))
POLICIES = ["decision-focused", "round-robin", "random", "no experiments"]


def real_cut(cfg, base, var, pct):
    sim = simulator.simulate(cfg, shift={var: twin.to_model_delta(var, pct, units)})
    w = slice(50, N)
    p0 = base["fail_prob"].iloc[w].mean()
    return float((p0 - sim["fail_prob"].iloc[w].mean()) / p0)


def run_test(seed, rnd, var, delta):
    """One round: 10 switchback cycles of `var` on fresh noise; per-cycle KPI differences."""
    sched = ex.schedule(100, CYCLES, BLOCK)
    cfg = simulator.SimConfig(seed=seed, T=len(sched) + 20, regime_change_t=10**6)
    run = simulator.simulate(cfg, shift={var: delta}, schedule=sched)
    return ex.cycle_differences(run[kpi].to_numpy(), 100, CYCLES, BLOCK, SETTLE)


def machine(seed: int, prior_rel: float = PRIOR_REL_SD) -> dict:
    cfg = simulator.SimConfig(seed=seed, T=N, regime_change_t=10**6)
    base = simulator.simulate(cfg)
    res = run_pcmci(base[V], tau_max=3, alpha=0.01, exogenous=truth["actionable"])
    edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
    scm = twin.fit_scm(base[V], edges)
    fm = twin.fit_failure(base[kpi], base["failure"])
    prior = {v: twin.total_effect(scm, v, kpi) for v in CANDS}
    true_eff = {}
    for v in CANDS:  # true long-run effect per model unit, from the simulator itself
        d = 1.0
        s = simulator.simulate(cfg, shift={v: d})
        true_eff[v] = float((s[kpi].iloc[200:] - base[kpi].iloc[200:]).mean() / d)
    out = {"seed": seed, "twin_effect": prior, "true_effect": true_eff, "policies": {}}
    rng = np.random.default_rng(seed)
    for pol in POLICIES:
        post = {v: {"mean": prior[v], "sd": prior_rel * max(abs(prior[v]), 1e-3),
                    "n_cycles": 0} for v in CANDS}
        diffs = {v: np.array([]) for v in CANDS}
        deltas = {v: twin.to_model_delta(v, (-1 if prior[v] > 0 else 1) * TEST_PCT, units)
                  for v in CANDS}
        curve, tested = [], []
        for rnd in range(ROUNDS + 1):
            eff = {v: post[v]["mean"] for v in CANDS}
            rec = twin.smallest_fix(scm, fm, base[kpi], kpi, CANDS, units, effects=eff)
            best = next((r for r in rec if r["fix"]), None)
            cut = real_cut(cfg, base, best["variable"], best["fix"]["pct"]) if best else 0.0
            curve.append({"steps": rnd * 2 * BLOCK * CYCLES,
                          "lever": best["variable"] if best else None,
                          "pct": best["fix"]["pct"] if best else None,
                          "predicted": best["fix"]["rel_reduction"] if best else None,
                          "real_cut": cut})
            if rnd == ROUNDS or pol == "no experiments":
                continue
            if pol == "decision-focused":
                v = ex.next_lever(rec, post) or (best or rec[0])["variable"]
            elif pol == "round-robin":
                v = CANDS[rnd % len(CANDS)]
            else:
                v = CANDS[int(rng.integers(len(CANDS)))]
            tested.append(v)
            d = run_test(10_000 + 100 * seed + rnd, rnd, v, deltas[v])  # same noise per round for all policies
            diffs[v] = np.r_[diffs[v], d]
            post[v] = ex.posterior_effect(prior[v], prior_rel * max(abs(prior[v]), 1e-3),
                                          diffs[v], deltas[v])
        if pol == "no experiments":
            curve = [dict(curve[0], steps=r * 2 * BLOCK * CYCLES) for r in range(ROUNDS + 1)]
        out["policies"][pol] = {"curve": curve, "tested": tested,
                                "final_effects": {v: post[v]["mean"] for v in CANDS}}
    return out


def summarise(ms):
    s = {"machines": len(ms), "steps_per_round": 2 * BLOCK * CYCLES, "target_cut": TARGET}
    gap = {p: np.array([[abs(c["real_cut"] - TARGET) for c in m["policies"][p]["curve"]]
                        for m in ms]) for p in POLICIES}
    cut = {p: np.array([[c["real_cut"] for c in m["policies"][p]["curve"]] for m in ms])
           for p in POLICIES}
    s["mean_gap_to_target_pts_by_round"] = {p: [round(100 * x, 1) for x in gap[p].mean(0)]
                                             for p in POLICIES}
    s["mean_real_cut_pct_by_round"] = {p: [round(100 * x, 1) for x in cut[p].mean(0)]
                                       for p in POLICIES}
    s["within_5pts_of_target_by_round"] = {p: [int(x) for x in (gap[p] <= 0.05).sum(0)]
                                           for p in POLICIES}
    s["worse_than_no_fix_final"] = {p: int((cut[p][:, -1] < 0).sum()) for p in POLICIES}
    # rounds needed to get within 5 pts and stay there for the rest of the budget
    def settle(g):
        ok = g <= 0.05
        for r in range(len(g)):
            if ok[r:].all():
                return r
        return None
    s["rounds_to_stay_within_5pts"] = {
        p: {"median": (float(np.median([x for x in v if x is not None]))
                       if any(x is not None for x in v) else None),
            "never": sum(x is None for x in v)}
        for p in POLICIES for v in [[settle(g) for g in gap[p]]]}
    # area under the gap curve over rounds 1..10 (lower = reaches the target sooner)
    auc = {p: gap[p][:, 1:].mean(1) for p in POLICIES}
    s["mean_gap_rounds_1_to_10_pts"] = {p: round(100 * float(auc[p].mean()), 1) for p in POLICIES}
    for p in ("round-robin", "random", "no experiments"):
        dlt = auc[p] - auc["decision-focused"]
        nz = dlt[np.abs(dlt) > 1e-12]
        s[f"decision_focused_vs_{p}"] = {
            "better_worse_tied": [int((dlt > 1e-12).sum()), int((dlt < -1e-12).sum()),
                                  int((np.abs(dlt) <= 1e-12).sum())],
            "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) >= 10 else None}
    s["decoy_tested_rounds"] = {p: float(np.mean([m["policies"][p]["tested"].count(decoy)
                                                  for m in ms])) for p in POLICIES}
    s["twin_effect_bias_pct_mean"] = {
        v: round(100 * float(np.mean([(m["twin_effect"][v] - m["true_effect"][v]) /
                                      m["true_effect"][v] for m in ms
                                      if abs(m["true_effect"][v]) > 1e-6])), 1)
        if any(abs(m["true_effect"][v]) > 1e-6 for m in ms) else None for v in CANDS}
    return s


if __name__ == "__main__":
    t0 = time.perf_counter()
    seeds = SEEDS[: int(sys.argv[1])] if len(sys.argv) > 1 else SEEDS
    ms = Parallel(n_jobs=-1)(delayed(machine)(s) for s in seeds)
    summary = summarise(ms)
    out = {"data": "SIMULATED", "protocol": __doc__.strip(), "summary": summary,
           "runtime_s": round(time.perf_counter() - t0, 1), "machines": ms}
    if len(sys.argv) == 1:
        (ROOT / "results" / "experiment_curve.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(summary, indent=2))
    print("runtime", out["runtime_s"])
