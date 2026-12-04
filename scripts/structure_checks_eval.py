"""How often do the structure checks (causaltwin/assumptions.py) fire?

1. False alarms: 100 different simulated plants (simulator.random_plant, the plants of the
   head-to-head benchmark), regime 1, all variables logged. These plants satisfy the twin's
   assumptions (linear, lagged, open loop), so every flag on a setpoint is a false alarm.
2. Same plants with ambient temperature HIDDEN (the hidden-confounder condition, where the
   twin's lever pick drops from 196 to 152 of 200): does a check fire, and does it fire more
   often when the twin's pick is wrong?
3. Red-team plants (scripts/redteam/breaks.py), 5 seeds each: is the break flagged, and what
   does the upload pipeline answer now?
ALL DATA SIMULATED. Writes results/structure_checks.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "redteam"))
warnings.filterwarnings("ignore")

import head_to_head as hh  # noqa: E402
from causaltwin import assumptions, simulator, twin  # noqa: E402
from causaltwin.discovery import run_pcmci  # noqa: E402

ACT = hh.truth["actionable"]


def plant(seed: int, hide: tuple[str, ...]) -> dict:
    warnings.filterwarnings("ignore")
    cfg = hh.make_cfg(seed, 1, random_plant=True)
    df = simulator.simulate(cfg)
    seen = [v for v in hh.V if v not in hide]
    X = df[seen]
    exo = [v for v in hh.truth["exogenous"] if v not in hide]
    edges = [(e["source"], e["target"], e["lag"]) for e in run_pcmci(X, 3, 0.01, exogenous=exo)["edges"]]
    c = assumptions.check_all(X, edges, hh.kpi, ACT, exo)
    scm = twin.fit_scm(X, edges)
    fm = twin.fit_failure(df[hh.kpi], df["failure"])
    pred = {(v, s): twin.what_if(scm, fm, df[hh.kpi], hh.kpi,
                                 {v: twin.to_model_delta(v, s * hh.PCT, hh.units)})["rel_reduction"]
            for v in ACT for s in (-1, 1)}
    pick = max(pred, key=pred.get)
    cut = {(v, s): hh.real_cut(cfg, df, v, s) for v in ACT for s in (-1, 1)}
    return {"seed": seed, "flags": c["flags"], "pick": list(pick),
            "pick_flagged": bool(c["flags"][pick[0]]), "any_flag": not c["structure_ok"],
            "pick_is_best": pick == max(cut, key=cut.get),
            "pred_cut": pred[pick], "real_cut": cut[pick]}


def summarise(rows):
    n = len(rows)
    by = {k: sum(1 for r in rows for v in ACT if k in r["flags"][v]) for k in ("feedback", "curvature", "same_step")}
    wrong = [r for r in rows if not r["pick_is_best"]]
    right = [r for r in rows if r["pick_is_best"]]
    return {"plants": n, "plants_with_any_flag": sum(r["any_flag"] for r in rows),
            "lever_checks_run": n * len(ACT), "flags_by_check": by,
            "pick_flagged": sum(r["pick_flagged"] for r in rows),
            "pick_wrong": len(wrong), "pick_wrong_and_flagged": sum(r["pick_flagged"] for r in wrong),
            "pick_right_but_flagged": sum(r["pick_flagged"] for r in right),
            "mean_abs_err_pts_flagged": float(np.mean([abs(r["pred_cut"] - r["real_cut"]) * 100 for r in rows if r["pick_flagged"]] or [np.nan])),
            "mean_abs_err_pts_unflagged": float(np.mean([abs(r["pred_cut"] - r["real_cut"]) * 100 for r in rows if not r["pick_flagged"]] or [np.nan]))}


def main(n: int = 100):
    out = {"data": "SIMULATED", "alpha": assumptions.ALPHA}
    for name, hide in (("all_logged", ()), ("ambient_hidden", ("ambient_temp",))):
        rows = Parallel(n_jobs=-1)(delayed(plant)(s, hide) for s in range(n))
        out[name] = {"summary": summarise(rows), "plants": rows}
        print(name, json.dumps(out[name]["summary"]), flush=True)
    import breaks
    rt = {}
    for k in ("control", "controller", "hidden_confounder", "u_shape_offset", "coarse", "same_step"):
        rows = [breaks.run(k, s) for s in range(5)]
        rt[k] = {"plans": [r["plan"] for r in rows], "flagged": sum(not r["structure_ok"] for r in rows),
                 "pred_cut": [r["pred_cut"] for r in rows], "true_cut": [r.get("true_cut") for r in rows]}
        print(k, json.dumps(rt[k]), flush=True)
    out["redteam"] = rt
    (ROOT / "results" / "structure_checks.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
