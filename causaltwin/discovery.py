"""Lagged causal discovery with PCMCI + ParCorr (tigramite), plus scoring vs ground truth."""
from __future__ import annotations

import numpy as np
import pandas as pd
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

Edge = tuple[str, str, int]  # (source, target, lag)


def link_assumptions(names: list[str], tau_max: int, exogenous: list[str] | None) -> dict | None:
    """Background knowledge: an exogenous variable (weather, an operator setpoint) has no
    parents except its own past. Everything else may have any lagged parent."""
    if not exogenous:
        return None
    la = {}
    for j, tgt in enumerate(names):
        allowed = [j] if tgt in exogenous else range(len(names))
        la[j] = {(i, -tau): "-?>" for i in allowed for tau in range(1, tau_max + 1)}
    return la


def run_pcmci(df: pd.DataFrame, tau_max: int = 3, alpha: float = 0.01,
              exogenous: list[str] | None = None, fdr_method: str = "none") -> dict:
    """Run PCMCI on a (T x N) frame. Returns edges with p-values and partial correlations.

    `exogenous`: variables that nothing in the machine can cause (see link_assumptions).
    `fdr_method="fdr_bh"` controls the false-discovery rate across all tested links
    (Benjamini-Hochberg), which matters with many sensors: N variables x N x tau_max
    tests at alpha = 0.01 produce false links by chance alone."""
    names = list(df.columns)
    pcmci = PCMCI(dataframe=pp.DataFrame(df.to_numpy(), var_names=names),
                  cond_ind_test=ParCorr(), verbosity=0)
    res = pcmci.run_pcmci(tau_min=1, tau_max=tau_max, pc_alpha=None, alpha_level=alpha,
                          link_assumptions=link_assumptions(names, tau_max, exogenous),
                          fdr_method=fdr_method)
    pm, vm = res["p_matrix"], res["val_matrix"]  # FDR-adjusted when fdr_method is set
    edges = []
    for i, src in enumerate(names):
        for j, tgt in enumerate(names):
            for tau in range(1, tau_max + 1):
                if pm[i, j, tau] < alpha:
                    edges.append({"source": src, "target": tgt, "lag": tau,
                                  "p_value": float(pm[i, j, tau]),
                                  "partial_corr": float(vm[i, j, tau]),
                                  "self_lag": src == tgt})
    return {"edges": edges, "alpha": alpha, "tau_max": tau_max,
            "p_matrix": pm, "val_matrix": vm, "var_names": names}


def edge_set(edges: list[dict], include_self: bool = False) -> set[Edge]:
    return {(e["source"], e["target"], e["lag"]) for e in edges
            if include_self or e["source"] != e["target"]}


def score(found: set[Edge], truth: set[Edge]) -> dict:
    """Precision / recall / F1 on lagged edges, and SHD on the summary graph."""
    tp = found & truth
    prec = len(tp) / len(found) if found else 0.0
    rec = len(tp) / len(truth) if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    sf = {(s, t) for s, t, _ in found}
    st = {(s, t) for s, t, _ in truth}
    shd = len(sf ^ st)
    return {"precision": prec, "recall": rec, "f1": f1, "shd_summary": shd,
            "n_found": len(found), "n_true": len(truth),
            "false_positives": sorted(found - truth), "false_negatives": sorted(truth - found)}


def parents_of(edges: list[dict], target: str) -> list[str]:
    return sorted({e["source"] for e in edges if e["target"] == target and e["source"] != target})


def bootstrap_confidence(df: pd.DataFrame, tau_max: int = 3, alpha: float = 0.01,
                         boot_samples: int = 100, blocklength: int = 10,
                         seed: int = 0, exogenous: list[str] | None = None) -> list[dict]:
    """Block-bootstrap PCMCI; return how often each lagged edge is found (0-1).

    Block bootstrap keeps short-range time dependence inside each resampled block.
    """
    names = list(df.columns)
    pcmci = PCMCI(dataframe=pp.DataFrame(df.to_numpy(), var_names=names),
                  cond_ind_test=ParCorr(), verbosity=0)
    out = pcmci.run_bootstrap_of(
        method="run_pcmci",
        method_args={"tau_min": 1, "tau_max": tau_max, "pc_alpha": None, "alpha_level": alpha,
                     "link_assumptions": link_assumptions(names, tau_max, exogenous)},
        boot_samples=boot_samples, boot_blocklength=blocklength, seed=seed)
    graphs = out["boot_results"]["graph"]  # (B, N, N, tau_max+1) of link strings
    freq = (graphs == "-->").mean(axis=0)
    rows = []
    for i, src in enumerate(names):
        for j, tgt in enumerate(names):
            for tau in range(1, tau_max + 1):
                if freq[i, j, tau] > 0:
                    rows.append({"source": src, "target": tgt, "lag": tau,
                                 "confidence": float(freq[i, j, tau]),
                                 "self_lag": src == tgt})
    return sorted(rows, key=lambda r: -r["confidence"])
