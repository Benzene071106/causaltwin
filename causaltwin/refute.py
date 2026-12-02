"""Refutation checks: try to break a recommended fix before an operator trusts it.

A causal estimate should survive attacks that would kill a spurious one. Each check
refits the twin under a deliberate change and asks whether the lever's effect on
the KPI behaves as a real cause would:

  placebo_time_shift   Replace the lever's history with the same series shifted far
                       in time (circularly). Its link to the KPI is now broken by
                       construction, so a real effect must collapse towards zero.
                       If it survives, the "effect" came from trends, not the lever.
  random_common_cause  Add a column of pure noise as an extra parent of every
                       variable. Nothing real changed, so the effect must stay put.
  data_halves          Refit on the first and on the second half of the data. A real
                       mechanism gives similar effects in both halves; a fluke does not.

All checks reuse fit_scm / total_effect, so they test the exact twin the app uses.
They cost a few OLS refits (milliseconds) and run live.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import twin

NOISE = "_random_common_cause"


def _effect(df: pd.DataFrame, edges, lever: str, kpi: str) -> float:
    return twin.total_effect(twin.fit_scm(df, edges), lever, kpi)


def placebo_time_shift(df: pd.DataFrame, edges, lever: str, kpi: str,
                       n_shifts: int = 20, seed: int = 0) -> dict:
    """Mean |effect| after replacing the lever by circularly shifted copies of itself,
    relative to the real |effect|. Passes if it falls below 25% of the real effect."""
    rng = np.random.default_rng(seed)
    real = _effect(df, edges, lever, kpi)
    n = len(df)
    lo = max(n // 5, 1)
    vals = []
    for k in rng.integers(lo, n - lo, n_shifts):
        d = df.copy()
        d[lever] = np.roll(df[lever].to_numpy(), int(k))
        vals.append(abs(_effect(d, edges, lever, kpi)))
    placebo = float(np.mean(vals))
    ratio = placebo / abs(real) if abs(real) > 1e-12 else np.inf
    return {"check": "placebo_time_shift", "real_effect": real, "placebo_effect_mean_abs": placebo,
            "ratio": float(ratio), "passed": bool(ratio < 0.25), "n": int(n_shifts)}


def random_common_cause(df: pd.DataFrame, edges, lever: str, kpi: str,
                        n_draws: int = 20, seed: int = 0) -> dict:
    """Largest relative change of the effect after adding a random common cause.
    Passes if the effect moves by less than 10% in every draw."""
    rng = np.random.default_rng(seed)
    real = _effect(df, edges, lever, kpi)
    targets = sorted({t for _, t, _ in edges} | {kpi})
    edges2 = list(edges) + [(NOISE, t, 1) for t in targets]
    worst = 0.0
    for _ in range(n_draws):
        d = df.copy()
        d[NOISE] = rng.standard_normal(len(df))
        e = _effect(d, edges2, lever, kpi)
        worst = max(worst, abs(e - real) / abs(real) if abs(real) > 1e-12 else np.inf)
    return {"check": "random_common_cause", "real_effect": real, "max_rel_change": float(worst),
            "passed": bool(worst < 0.10), "n": int(n_draws)}


def data_halves(df: pd.DataFrame, edges, lever: str, kpi: str) -> dict:
    """Effect refitted on each half. Passes if both halves agree in sign with the full
    data and differ from each other by less than 50% of the full effect."""
    real = _effect(df, edges, lever, kpi)
    h = len(df) // 2
    a, b = _effect(df.iloc[:h], edges, lever, kpi), _effect(df.iloc[h:], edges, lever, kpi)
    same_sign = np.sign(a) == np.sign(real) == np.sign(b)
    gap = abs(a - b) / abs(real) if abs(real) > 1e-12 else np.inf
    return {"check": "data_halves", "real_effect": real, "first_half": a, "second_half": b,
            "rel_gap": float(gap), "passed": bool(same_sign and gap < 0.5)}


def refute(df: pd.DataFrame, edges, lever: str, kpi: str, seed: int = 0) -> dict:
    """Run every check on one lever. `verdict` is 'survived' only if all pass."""
    checks = [placebo_time_shift(df, edges, lever, kpi, seed=seed),
              random_common_cause(df, edges, lever, kpi, seed=seed),
              data_halves(df, edges, lever, kpi)]
    n_pass = sum(c["passed"] for c in checks)
    return {"lever": lever, "checks": checks, "passed": n_pass, "total": len(checks),
            "verdict": "survived" if n_pass == len(checks) else "questionable"}


LABELS = {
    "placebo_time_shift": ("Placebo: lever shifted in time",
                           lambda c: f"effect falls to {100 * c['ratio']:.0f}% of the real one"),
    "random_common_cause": ("Random common cause added",
                            lambda c: f"effect moves at most {100 * c['max_rel_change']:.1f}%"),
    "data_halves": ("First half vs second half of the data",
                    lambda c: f"{c['first_half']:+.2f} vs {c['second_half']:+.2f} "
                              f"(full data {c['real_effect']:+.2f})"),
}
