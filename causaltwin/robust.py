"""Robust fix: the smallest change that still reaches the target in the WORST 10% of
plausible twins, not just on average.

The usual smallest fix aims exactly at the target with the best-estimate twin, so it
undershoots about half the time. Here the twin is refitted on B block-bootstrap
resamples of the data (each one a plausible plant), and for every candidate change the
predicted cut is computed under each resample. Two risk rules are reported:

  q10   - the 10th percentile of the predicted cut ("in 9 of 10 plausible plants the
          cut is at least this"), the quantile rule;
  cvar10 - the mean of the worst 10% of predicted cuts (conditional value at risk),
          which also looks at how bad the bad cases are. Stricter than q10.

The robust fix is the smallest |%| whose cvar10 still reaches the target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import twin


def _resample_index(n: int, block: int, rng) -> np.ndarray:
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, nb)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def bootstrap_twins(df: pd.DataFrame, edges, kpi: str, levers: list[str], B: int = 100,
                    block: int = 50, failure_col: str = "failure", seed: int = 0) -> list[dict]:
    """Refit the twin on B moving-block resamples. Each entry keeps what a what-if needs:
    the resampled KPI series, the failure model and each lever's total effect."""
    rng = np.random.default_rng(seed)
    cols = [c for c in df.columns if c != failure_col]
    out = []
    for _ in range(B):
        s = df.iloc[_resample_index(len(df), block, rng)].reset_index(drop=True)
        if s[failure_col].nunique() < 2:
            continue
        scm = twin.fit_scm(s[cols], edges)
        fm = twin.fit_failure(s[kpi], s[failure_col])
        out.append({"kpi": s[kpi].to_numpy(), "fm": fm,
                    "effects": {v: twin.total_effect(scm, v, kpi) for v in levers}})
    return out


def cut_distribution(twins: list[dict], lever: str, pct: float, units: dict) -> np.ndarray:
    """Predicted relative cut in failure probability under every bootstrap twin."""
    d = twin.to_model_delta(lever, pct, units)
    vals = []
    for t in twins:
        p0 = t["fm"].prob(t["kpi"]).mean()
        p1 = t["fm"].prob(t["kpi"] + t["effects"][lever] * d).mean()
        vals.append((p0 - p1) / p0 if p0 > 0 else 0.0)
    return np.asarray(vals)


def risk_summary(cuts: np.ndarray, alpha: float = 0.10) -> dict:
    srt = np.sort(cuts)
    k = max(1, int(np.ceil(alpha * len(srt))))
    return {"mean": float(cuts.mean()), "q10": float(np.quantile(cuts, alpha)),
            "cvar10": float(srt[:k].mean()), "n": int(len(cuts))}


def robust_fix(twins: list[dict], levers: list[str], units: dict, target: float,
               max_pct: float = 30.0, step: float = 0.5, rule: str = "cvar10") -> list[dict]:
    """For each lever, the smallest |%| (helpful direction from the mean effect) whose
    `rule` statistic reaches the target. Sorted by |%|; unreachable levers last."""
    out = []
    grid = np.arange(step, max_pct + 1e-9, step)
    for v in levers:
        mean_eff = float(np.mean([t["effects"][v] for t in twins]))
        sign = -1.0 if mean_eff > 0 else 1.0
        best = None
        if abs(mean_eff) > 1e-12:
            for pct in grid:
                r = risk_summary(cut_distribution(twins, v, sign * pct, units))
                if r[rule] >= target:
                    best = {"pct": float(sign * pct), **r}
                    break
        out.append({"variable": v, "fix": best, "rule": rule})
    out.sort(key=lambda r: abs(r["fix"]["pct"]) if r["fix"] else np.inf)
    return out


def compare(twins: list[dict], point_rec: list[dict], robust_rec: list[dict], units: dict) -> dict:
    """Side by side for the best lever: the point fix's risk profile vs the robust fix."""
    p = next((r for r in point_rec if r["fix"]), None)
    rb = next((r for r in robust_rec if r["fix"]), None)
    out = {}
    if p:
        out["point"] = {"variable": p["variable"], "pct": p["fix"]["pct"],
                        **risk_summary(cut_distribution(twins, p["variable"], p["fix"]["pct"], units))}
    if rb:
        out["robust"] = {"variable": rb["variable"], "pct": rb["fix"]["pct"],
                         **{k: rb["fix"][k] for k in ("mean", "q10", "cvar10", "n")}}
    return out
