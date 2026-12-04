"""One-shot real-hardware test on the Causal Chambers wind tunnel.

Protocol (fixed before this was run): docs/causal-chambers-preregistration.md
Output: results/chambers.json

    python scripts/chambers_eval.py            # downloads ~100 MB into data/chambers once
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin import chambers as cc  # noqa: E402
from causaltwin import twin  # noqa: E402
from causaltwin.baselines import granger_parents, lagged_correlation_parents  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

warnings.filterwarnings("ignore")
DATA = ROOT / "data" / "chambers"
TAU, ALPHA = 3, 0.01
N_WALKS = 16


def reachable(edges: set, src: str, tgt: str) -> bool:
    seen, stack = {src}, [src]
    while stack:
        u = stack.pop()
        for s, t in edges:
            if s == u and t not in seen:
                if t == tgt:
                    return True
                seen.add(t)
                stack.append(t)
    return False


def corr_graph(df):
    out = set()
    for t in df.columns:
        lc = lagged_correlation_parents(df, t, max_lag=TAU, threshold=0.3)
        out |= {(s, t) for s in lc.loc[lc.flagged, "source"]}
    return out


def granger_graph(df):
    out = set()
    for t in df.columns:
        g = granger_parents(df, t, max_lag=TAU, alpha=ALPHA)
        out |= {(s, t) for s in g.loc[g.flagged, "source"]}
    return out


def load_experiments():
    root = cc.fetch("wt_validate_v1", DATA).parent
    files = sorted(p.stem for p in (root / "wt_validate_v1").rglob("validate_*.csv")
                   if p.stem.split("validate_")[1].startswith(("load_in", "load_out", "hatch", "pot")))
    exps = []
    for f in files:
        df = pd.read_csv(cc.csv_path(root, "wt_validate_v1", f))
        switched = [a for a in cc.ACTUATORS if df[a].nunique() > 1]
        assert len(switched) == 1, (f, switched)
        exps.append({"file": f, "df": df, **cc.real_effects(df, switched[0])})
    n_pairs = sum(len(e["sensors"]) for e in exps)
    for e in exps:
        for s, v in e["sensors"].items():
            v["class"] = cc.classify(v["p"], n_pairs)
    # best-lever table from the main experiments (hatch files pooled)
    main_real, main_sig, main_delta = {}, {}, {}
    for a, fs in cc.MAIN_EXPERIMENTS.items():
        df = pd.concat([next(e["df"] for e in exps if e["file"] == f) for f in fs])
        r = cc.real_effects(df, a)
        main_real[a] = {s: v["effect"] for s, v in r["sensors"].items()}
        main_sig[a] = {s: cc.classify(v["p"], n_pairs) == "effect" for s, v in r["sensors"].items()}
        main_delta[a] = r["high"] - r["low"]
    main_real["_sig"] = main_sig
    return exps, n_pairs, main_real, main_delta


def predictors(df, edges_by_method):
    """Return {method: f(actuator, sensor) -> (per-unit effect, claims)} for one walk."""
    out = {}
    for m, lagged in edges_by_method.items():
        scm = twin.fit_scm(df, lagged)
        summ = cc.summary(lagged)

        def f(a, s, scm=scm, summ=summ):
            if a not in scm.names or s not in scm.names:
                return 0.0, False
            if not reachable(summ, a, s):
                return 0.0, False
            return twin.total_effect(scm, a, s), True
        out[m] = f
    out["corr_slope"] = lambda a, s: (cc.corr_slope(df, a, s) if a in df and s in df else (0.0, False))
    out["all_sensor_regression"] = lambda a, s: (cc.all_sensor_coef(df, a, s) if a in df and s in df
                                                 else (0.0, False))
    return out


def main():
    t0 = time.time()
    wroot = cc.fetch("wt_walks_v1", DATA).parent
    exps, n_pairs, main_real, main_delta = load_experiments()
    per_walk = []
    for i in range(1, N_WALKS + 1):
        raw = pd.read_csv(cc.csv_path(wroot, "wt_walks_v1", f"actuators_random_walk_{i}"))
        V = cc.varying(raw)
        df = raw[V].astype(float).reset_index(drop=True)
        truth = cc.truth_edges(V)
        exo = [a for a in cc.ACTUATORS if a in V]
        m1 = run_pcmci(df, tau_max=TAU, alpha=ALPHA)
        m2 = run_pcmci(df, tau_max=TAU, alpha=ALPHA, exogenous=exo)
        lag1 = [(e["source"], e["target"], e["lag"]) for e in m1["edges"]]
        lag2 = [(e["source"], e["target"], e["lag"]) for e in m2["edges"]]
        graphs = {"twin_M1": cc.summary(lag1), "twin_M2": cc.summary(lag2),
                  "lagged_correlation": corr_graph(df), "granger": granger_graph(df),
                  "knowledge_only": cc.knowledge_only(V)}
        gscore = {m: cc.score_graph(g, truth) for m, g in graphs.items()}
        preds = predictors(df, {"twin_M1": lag1, "twin_M2": lag2})
        escore = {}
        for m, f in preds.items():
            pairs = []
            for e in exps:
                d = e["high"] - e["low"]
                for s, v in e["sensors"].items():
                    unit, claims = f(e["actuator"], s)
                    pairs.append({"real": v["effect"], "real_class": v["class"],
                                  "pred": unit * d, "claims": claims})
            em = cc.effect_metrics(pairs)
            pred_main = {a: {s: f(a, s)[0] * main_delta[a] for s in cc.SENSORS}
                         for a in cc.MAIN_EXPERIMENTS}
            bl = cc.best_lever(main_real, pred_main)
            em["I3_best_lever"] = bl["I3_best_lever"]
            em["I3_detail"] = bl["detail"]
            escore[m] = em
        per_walk.append({"walk": i, "n_rows": len(df), "variables": V, "n_true_edges": len(truth),
                         "graph": gscore, "effects": escore,
                         "twin_M2_false_positives": sorted(map(list, graphs["twin_M2"] - truth)),
                         "twin_M2_missed": sorted(map(list, truth - graphs["twin_M2"]))})
        print(f"walk {i}: F1 " + ", ".join(f"{m} {s['f1']:.2f}" for m, s in gscore.items()), flush=True)

    def mean(path):
        vals = [path(w) for w in per_walk]
        vals = [v for v in vals if v == v]
        return float(np.mean(vals)) if vals else float("nan")

    gm = list(per_walk[0]["graph"])
    em = list(per_walk[0]["effects"])
    graph_summary = {m: {k: mean(lambda w, m=m, k=k: w["graph"][m][k])
                         for k in ["precision", "recall", "f1", "shd", "n_found"]} for m in gm}
    for m in gm:
        graph_summary[m]["walks_beating_twin_M2_on_f1"] = sum(
            w["graph"][m]["f1"] > w["graph"]["twin_M2"]["f1"] for w in per_walk)
    effect_summary = {m: {k: mean(lambda w, m=m, k=k: w["effects"][m][k])
                          for k in ["I1_sign", "I2_null", "I3_best_lever",
                                    "I4_median_abs_log10", "I4_within_2x"]} for m in em}
    tw = graph_summary["twin_M2"]["f1"]
    verdict_graph = all(tw > graph_summary[b]["f1"] for b in ["lagged_correlation", "granger"])
    verdict_effects = {}
    for b in ["corr_slope", "all_sensor_regression"]:
        for k in ["I1_sign", "I2_null", "I3_best_lever"]:
            verdict_effects[f"{k} vs {b}"] = ("win" if effect_summary["twin_M2"][k] > effect_summary[b][k]
                                              else "tie" if effect_summary["twin_M2"][k] == effect_summary[b][k]
                                              else "loss")
        k = "I4_median_abs_log10"
        verdict_effects[f"{k} vs {b}"] = ("win" if effect_summary["twin_M2"][k] < effect_summary[b][k]
                                          else "tie" if effect_summary["twin_M2"][k] == effect_summary[b][k]
                                          else "loss")
    out = {
        "data": "Causal Chambers wind tunnel (real lab hardware, not an industrial plant); "
                "train wt_walks_v1 actuators_random_walk_1..16, test wt_validate_v1",
        "protocol": "docs/causal-chambers-preregistration.md",
        "settings": {"tau_max": TAU, "alpha": ALPHA, "fdr": "none"},
        "n_effect_pairs": n_pairs,
        "real_effect_classes": {c: sum(v["class"] == c for e in exps for v in e["sensors"].values())
                                for c in ["effect", "null", "ambiguous"]},
        "real_experiments": [{"file": e["file"], "actuator": e["actuator"], "low": e["low"],
                              "high": e["high"], "n_rows": len(e["df"]),
                              "sensors": e["sensors"]} for e in exps],
        "graph_summary": graph_summary,
        "effect_summary": effect_summary,
        "verdict": {"twin_wins_graph_test": verdict_graph,
                    "twin_beats_knowledge_only_f1": tw > graph_summary["knowledge_only"]["f1"],
                    "effects": verdict_effects},
        "per_walk": per_walk,
        "runtime_s": round(time.time() - t0, 1),
    }
    (ROOT / "results" / "chambers.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"graph": graph_summary, "effects": effect_summary, "verdict": out["verdict"],
                      "classes": out["real_effect_classes"]}, indent=1))


if __name__ == "__main__":
    main()
