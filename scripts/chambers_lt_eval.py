"""One-shot real-hardware test on the Causal Chambers light tunnel.

Protocol (fixed before this was run): docs/causal-chambers-light-tunnel-preregistration.md
Output: results/chambers_lt.json

    python scripts/chambers_lt_eval.py      # downloads ~6 MB into data/chambers once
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
sys.path.insert(0, str(ROOT / "scripts"))

from causaltwin import chambers as cc  # noqa: E402
from causaltwin import chambers_lt as lt  # noqa: E402
from causaltwin import twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402
from chambers_eval import corr_graph, granger_graph, reachable  # noqa: E402

warnings.filterwarnings("ignore")
DATA = ROOT / "data" / "chambers"
cc.MD5.update(lt.MD5)


def effect_fn(df, lagged):
    scm = twin.fit_scm(df, lagged)
    summ = cc.summary(lagged)

    def f(a, s):
        if not reachable(summ, a, s):
            return 0.0, False
        return twin.total_effect(scm, a, s), True
    return f


def main():
    t0 = time.time()
    wroot = cc.fetch("lt_walks_v1", DATA).parent
    iroot = cc.fetch("lt_interventions_standard_v1", DATA).parent
    train = pd.read_csv(cc.csv_path(wroot, "lt_walks_v1", "actuators_white"))[lt.VARIABLES].astype(float)
    ref = pd.read_csv(cc.csv_path(iroot, "lt_interventions_standard_v1", "uniform_reference"))
    stems = [p.stem for p in (iroot / "lt_interventions_standard_v1").rglob("uniform_*.csv")]
    files = lt.intervention_files(stems)
    exps = []
    for f, a in files:
        e = pd.read_csv(cc.csv_path(iroot, "lt_interventions_standard_v1", f))
        exps.append({"file": f, **lt.real_shift(ref, e, a)})
    n_pairs = sum(len(e["sensors"]) for e in exps)
    for e in exps:
        for v in e["sensors"].values():
            v["class"] = cc.classify(v["p"], n_pairs)
    mids = [e for e in exps if e["file"].endswith("_mid")]
    main_real = {e["actuator"]: {s: v["effect"] for s, v in e["sensors"].items()} for e in mids}
    main_real["_sig"] = {e["actuator"]: {s: v["class"] == "effect" for s, v in e["sensors"].items()} for e in mids}
    main_delta = {e["actuator"]: e["delta"] for e in mids}

    truth = lt.truth_edges()
    per_block = []
    for b, df in enumerate(lt.blocks(train)):
        m1 = run_pcmci(df, tau_max=3, alpha=0.01)
        m2 = run_pcmci(df, tau_max=3, alpha=0.01, exogenous=lt.ACTUATORS)
        c = lt.run_pcmciplus(df, tau_max=1, pc_alpha=0.01)
        lag1 = [(e["source"], e["target"], e["lag"]) for e in m1["edges"]]
        lag2 = [(e["source"], e["target"], e["lag"]) for e in m2["edges"]]
        graphs = {"twin_M1": cc.summary(lag1), "twin_M2": cc.summary(lag2),
                  "same_step_variant_C": c["summary"],
                  "lagged_correlation": corr_graph(df), "granger": granger_graph(df),
                  "same_step_correlation": lt.same_step_corr_graph(df),
                  "knowledge_only": lt.knowledge_only()}
        gscore = {m: cc.score_graph(g, truth) for m, g in graphs.items()}
        preds = {"twin_M1": effect_fn(df, lag1), "twin_M2": effect_fn(df, lag2),
                 "same_step_variant_C": effect_fn(df, c["lagged"]),
                 "corr_slope": lambda a, s, df=df: cc.corr_slope(df, a, s),
                 "all_sensor_regression": lambda a, s, df=df: cc.all_sensor_coef(df, a, s)}
        escore = {}
        for m, f in preds.items():
            pairs = []
            for e in exps:
                for s, v in e["sensors"].items():
                    unit, claims = f(e["actuator"], s)
                    pairs.append({"real": v["effect"], "real_class": v["class"],
                                  "pred": unit * e["delta"], "claims": claims})
            em = cc.effect_metrics(pairs)
            pred_main = {a: {s: f(a, s)[0] * main_delta[a] for s in lt.SENSORS} for a in main_delta}
            bl = cc.best_lever(main_real, pred_main, sensors=lt.SENSORS)
            em["I3_best_lever"], em["I3_detail"] = bl["I3_best_lever"], bl["detail"]
            escore[m] = em
        per_block.append({"block": b, "graph": gscore, "effects": escore,
                          "variant_C_unoriented_links": c["n_unoriented"],
                          "twin_M2_n_actuator_links": sum(s in lt.ACTUATORS for s, _ in graphs["twin_M2"])})
        print(f"block {b}: F1 " + ", ".join(f"{m} {s['f1']:.2f}" for m, s in gscore.items()), flush=True)

    def mean(fn):
        vals = [v for v in (fn(w) for w in per_block) if v == v]
        return float(np.mean(vals)) if vals else float("nan")

    gm, em = list(per_block[0]["graph"]), list(per_block[0]["effects"])
    graph_summary = {m: {k: mean(lambda w, m=m, k=k: w["graph"][m][k])
                         for k in ["precision", "recall", "f1", "shd", "n_found"]} for m in gm}
    effect_summary = {m: {k: mean(lambda w, m=m, k=k: w["effects"][m][k])
                          for k in ["I1_sign", "I2_null", "I3_best_lever", "I4_median_abs_log10",
                                    "I4_within_2x"]} for m in em}

    def verdict(who):
        g = all(graph_summary[who]["f1"] > graph_summary[b]["f1"]
                for b in ["lagged_correlation", "granger", "same_step_correlation"])
        eff = {}
        for b in ["corr_slope", "all_sensor_regression"]:
            for k in ["I1_sign", "I2_null", "I3_best_lever", "I4_median_abs_log10"]:
                x, y = effect_summary[who][k], effect_summary[b][k]
                better = x < y if k.startswith("I4") else x > y
                eff[f"{k} vs {b}"] = "win" if better else "tie" if x == y else "loss"
        return {"wins_graph_test": g,
                "beats_knowledge_only_f1": graph_summary[who]["f1"] > graph_summary["knowledge_only"]["f1"],
                "effects": eff}

    out = {
        "data": "Causal Chambers light tunnel (real lab hardware, not an industrial plant); train "
                "lt_walks_v1 actuators_white.csv in 10 blocks of 2,000 rows; test lt_interventions_standard_v1",
        "protocol": "docs/causal-chambers-light-tunnel-preregistration.md",
        "note": "same_step_variant_C is NOT what the app runs (declared variant, PCMCI+ tau_min 0)",
        "n_true_edges": len(truth), "n_effect_pairs": n_pairs,
        "real_effect_classes": {k: sum(v["class"] == k for e in exps for v in e["sensors"].values())
                                for k in ["effect", "null", "ambiguous"]},
        "real_experiments": exps,
        "graph_summary": graph_summary, "effect_summary": effect_summary,
        "verdict": {"app_twin_M2": verdict("twin_M2"), "variant_C_not_in_app": verdict("same_step_variant_C")},
        "per_block": per_block, "runtime_s": round(time.time() - t0, 1),
    }
    (ROOT / "results" / "chambers_lt.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"graph": graph_summary, "effects": effect_summary, "verdict": out["verdict"],
                      "classes": out["real_effect_classes"]}, indent=1))


if __name__ == "__main__":
    main()
