"""Cached data access and live twin computations shared by every page.

Moved unchanged from the single-file app: heavy work (PCMCI, bootstrap, sliding
windows) is precomputed by scripts/ into results/; the twin is fitted and
queried live. Nothing here is hard-coded: every number comes from data/ or results/.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from causaltwin import simulator, twin
from causaltwin.viz import graph_figure

ROOT = Path(__file__).resolve().parents[1]
REGIME_LABELS = ["Regime 1 · healthy (t < 2000)", "Regime 2 · degraded coolant (t ≥ 2000)"]
REGIME_SHORT = ["Regime 1 · healthy", "Regime 2 · degraded coolant"]


@st.cache_data
def load():
    df = pd.read_csv(ROOT / "data" / "sim_machine.csv", index_col="t")
    truth = json.loads((ROOT / "data" / "truth.json").read_text())
    disc = json.loads((ROOT / "results" / "discovery.json").read_text())
    dyn = json.loads((ROOT / "results" / "dynamic.json").read_text())
    rec = json.loads((ROOT / "results" / "recommendations.json").read_text())
    return df, truth, disc, dyn, rec


@st.cache_data
def load_json(name: str):
    return json.loads((ROOT / "results" / name).read_text())


def load_h2h():
    """Summary of scripts/head_to_head.py (200 simulated machines per condition)."""
    return load_json("head_to_head.json")["summary"]


@st.cache_data
def headline():
    """Numbers for the headline strip, read from results/ (nothing hard-coded)."""
    _, truth_, disc_, _, rec_ = load()
    a4 = load_json("ai4i.json")
    regs = disc_["regimes"]
    decoy = truth_["decoy"]
    err = max(abs(c["predicted_rel_reduction"] - c["simulated_rel_reduction"])
              for r in rec_["regimes"] for c in r["simulator_check"])
    return {
        "n_regimes": len(regs),
        "decoy_rejected": sum(decoy not in r["kpi_parents"]["pcmci"] for r in regs),
        "decoy_corr": sum(decoy in r["kpi_parents"]["lagged_corr"] for r in regs),
        "decoy_granger": sum(decoy in r["kpi_parents"]["granger"] for r in regs),
        "precision": min(r["stable_graph_score"]["precision"] for r in regs),
        "recall": min(r["stable_graph_score"]["recall"] for r in regs),
        "max_err_pts": 100 * err,
        "ai4i_fixed": a4["verification_on_published_rules"]["no_tool_change"]["fixed_under_published_rules"],
        "ai4i_at_risk": a4["at_risk_machines"],
        "ai4i_naive": a4["naive_correlation_policy"]["fixed"],
        "h2h": load_h2h()["regime 1 (method built here)"],
    }


def sim_check(regime_idx: int) -> dict:
    """The simulator check of the recommended fixes for one regime, as every page shows it.
    Levers the twin says do nothing (the decoy: predicted cut 0, range 0-0) are kept apart, so
    they don't pad the "inside the 90% range" count. `err_pts` is the largest |predicted - observed|
    in percentage points of relative cut, the same number in the status bar and on Simulate."""
    chk = load()[4]["regimes"][regime_idx]["simulator_check"]
    real = [c for c in chk if abs(c["predicted_rel_reduction"]) > 1e-9]
    null = [c for c in chk if abs(c["predicted_rel_reduction"]) <= 1e-9]
    return {"all": chk, "real": real, "null": null,
            "inside": sum(1 for c in real if c["simulated_inside_interval"]), "n": len(real),
            "err_pts": 100 * max(abs(c["predicted_rel_reduction"] - c["simulated_rel_reduction"]) for c in chk)}


@st.cache_data
def load_ai4i():
    from causaltwin import ai4i
    res = load_json("ai4i.json")
    fixes = pd.read_csv(ROOT / "results" / "ai4i_fixes.csv")
    raw = ai4i.load(ROOT / "data" / "ai4i2020.csv")
    return res, fixes, raw


@st.cache_resource
def fitted_twin(regime_idx: int):
    df, truth, disc, _, _ = load()
    reg, dreg = truth["regimes"][regime_idx], disc["regimes"][regime_idx]
    seg = df.iloc[reg["t_start"]:reg["t_end"]]
    edges = [(e["source"], e["target"], e["lag"]) for e in dreg["bootstrap_confidence"]
             if e["confidence"] >= 0.9]
    scm = twin.fit_scm(seg[truth["variables"]], edges)
    fm = twin.fit_failure(seg[truth["kpi"]], seg["failure"])
    return scm, fm, seg


def candidates() -> list[str]:
    truth = load()[1]
    return truth["actionable"] + [truth["decoy"]]


@st.cache_data
def cached_fix(regime_idx: int, target_pct: int):
    """Smallest-fix search is the slowest live step; cache it per regime and target."""
    scm_, fm_, seg_ = fitted_twin(regime_idx)
    truth_ = load()[1]
    return twin.smallest_fix(scm_, fm_, seg_[truth_["kpi"]], truth_["kpi"], candidates(),
                             truth_["units"], target_rel_reduction=target_pct / 100)


def _stable_edges(regime_idx: int):
    disc_ = load()[2]
    return [(e["source"], e["target"], e["lag"]) for e in disc_["regimes"][regime_idx]["bootstrap_confidence"]
            if e["confidence"] >= 0.9]


@st.cache_data
def cached_plan(regime_idx: int, target_pct: int):
    """Single fix, combined fixes (2-3 setpoints) and the operator verdict for a target."""
    scm_, fm_, seg_ = fitted_twin(regime_idx)
    truth_ = load()[1]
    kpi, units, act = truth_["kpi"], truth_["units"], truth_["actionable"]
    rec = cached_fix(regime_idx, target_pct)
    combos = twin.combined_fix(scm_, fm_, seg_[kpi], kpi, act, units, target_pct / 100,
                               max_size=len(act))
    not_act = [v for v in truth_["variables"] if v not in act]
    plan = twin.fix_plan(rec, combos, scm_, kpi, not_act)
    return {"combos": combos, "plan": plan,
            "sentence": twin.plan_sentence(plan, units, target_pct / 100)}


@st.cache_data
def cached_refute(regime_idx: int, lever: str):
    """Refutation checks on one lever, on the exact twin the page shows."""
    from causaltwin import refute
    _, _, seg_ = fitted_twin(regime_idx)
    truth_ = load()[1]
    return refute.refute(seg_[truth_["variables"]], _stable_edges(regime_idx), lever, truth_["kpi"])


@st.cache_data(max_entries=64)
def cached_graph(edges, title, highlight=None):
    """Building the arrow annotations is the slowest part of a rerun, so cache per input."""
    return graph_figure(edges, load()[1], title, highlight=set(highlight) if highlight else None)


@st.cache_data
def cached_interval(regime_idx: int, var: str, pct: float):
    """90% range of a prediction: refit the twin on 100 block-bootstrap resamples."""
    _, truth_, disc_, _, _ = load()
    _, _, seg_ = fitted_twin(regime_idx)
    edges = [(e["source"], e["target"], e["lag"]) for e in disc_["regimes"][regime_idx]["bootstrap_confidence"]
             if e["confidence"] >= 0.9]
    return twin.effect_interval(seg_[truth_["variables"] + ["failure"]], edges, truth_["kpi"],
                                {var: twin.to_model_delta(var, pct, truth_["units"])}, B=100)


@st.cache_resource
def replay(regime_idx: int):
    from causaltwin import counterfactual as cf
    scm_, _, seg_ = fitted_twin(regime_idx)
    return cf.Replay(scm_, seg_.reset_index(drop=True))


@st.cache_data
def explain_one(regime_idx: int, pos: int):
    """Counterfactual explanation of the failure at row `pos` of the regime, plus the
    simulator's verdict for each suggested change (same noise)."""
    from causaltwin import counterfactual as cf
    truth_ = load()[1]
    _, fm_, seg_ = fitted_twin(regime_idx)
    rp = replay(regime_idx)
    t0 = truth_["regimes"][regime_idx]["t_start"]
    ex = cf.explain_failure(rp, fm_, truth_["kpi"], pos, candidates(), truth_["units"], 20, 10.0,
                            t_offset=t0)
    for a in ex["actions"]:
        d = twin.to_model_delta(a["variable"], a["pct"], truth_["units"])
        sim = simulator.simulate(simulator.SimConfig(), shift={a["variable"]: d},
                                 shift_from=t0 + pos - 20)
        a["actually_avoided"] = bool(sim["failure"].iloc[t0 + pos] == 0)
    best = ex["actions"][0]
    lo, hi = max(rp.L, pos - 40), min(len(seg_) - 1, pos + 5)
    xs = rp.run(pos - 20, hi, shift={best["variable"]: twin.to_model_delta(best["variable"], best["pct"], truth_["units"])})
    ex["window"] = {"t": [t0 + i for i in range(lo, hi + 1)],
                    "observed": rp.X[lo:hi + 1, rp.idx[truth_["kpi"]]].tolist(),
                    "counterfactual": xs[lo:hi + 1, rp.idx[truth_["kpi"]]].tolist()}
    ex["sentence"] = cf.sentence(ex, truth_["kpi"])
    ex["t_abs"] = t0 + pos
    return ex


@st.cache_data
def csv_bytes():
    return load()[0].to_csv().encode()


@st.cache_data
def baseline_risk(regime_idx: int) -> float:
    """Average P(failure) from the twin's failure model over the regime."""
    _, fm_, seg_ = fitted_twin(regime_idx)
    return float(fm_.prob(seg_[load()[1]["kpi"]].to_numpy()).mean())


def n_failures(regime_idx: int) -> int:
    """Failure events recorded in a regime (the count in the status bar)."""
    df_, truth_ = load()[:2]
    reg = truth_["regimes"][regime_idx]
    return int(df_["failure"].iloc[reg["t_start"]:reg["t_end"]].sum())


def regime() -> int:
    return int(st.session_state.get("regime", 0))


def pretty(v: str) -> str:
    return v.replace("_", " ")


def pct_label(v: str, pct: float) -> str:
    u = load()[1]["units"][v]
    phys = u["nominal"] * (1 + pct / 100)
    sep = "" if u["unit"] == "%" else " "
    return f"{pct:+.1f}% ({u['nominal']:g} → {phys:.4g}{sep}{u['unit']})"


@st.cache_data
def cached_checks(regime_idx: int) -> dict:
    """Structure checks (feedback, curvature, same-step, hidden-cause robustness) on the
    exact twin the page shows, for the actionable setpoints."""
    from causaltwin import assumptions
    _, _, seg_ = fitted_twin(regime_idx)
    truth_ = load()[1]
    exo = [truth_["confounder"]] + truth_["actionable"]
    c = assumptions.check_all(seg_[truth_["variables"]], _stable_edges(regime_idx), truth_["kpi"],
                              truth_["actionable"], exo)
    c["messages"] = assumptions.messages(c, truth_["kpi"])
    return c
