"""Next-best experiment: when observational data cannot settle whether a lever is a
cause, design the smallest safe test that can, run it, and update the twin.

Design: a switchback experiment. The lever is shifted ON for `block` steps and OFF for
`block` steps, for K cycles, in counterbalanced order (ON-OFF, OFF-ON, ...). The first `settle` steps of each block are skipped
(the process needs time to respond). Slow drifts, such as the weather, hit ON and OFF
blocks alike and cancel in the per-cycle difference.

Sample size: the per-cycle noise is measured on history with a placebo (the same
on/off split applied to data where nothing was changed). K is the number of cycles
needed to detect the twin's predicted effect with 90% power at the 5% level (t-test).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from . import twin



def cycles_needed(sd: float, effect: float, power: float = 0.9, alpha: float = 0.05,
                  k_max: int = 10_000) -> float:
    """Smallest K with a two-sided one-sample t-test of K cycle differences reaching `power`."""
    if abs(effect) < 1e-12:
        return math.inf
    for k in range(3, k_max):
        need = stats.t.ppf(1 - alpha / 2, k - 1) + stats.t.ppf(power, k - 1)
        if math.sqrt(k) * abs(effect) / sd >= need:
            return k
    return math.inf


def _on_first(k: int) -> bool:
    """Counterbalanced order ON-OFF, OFF-ON, ON-OFF, ... so a steady drift cancels."""
    return k % 2 == 0


def schedule(start: int, cycles: int, block: int) -> np.ndarray:
    on = np.zeros(start + 2 * block * cycles, dtype=int)
    for k in range(cycles):
        a = start + 2 * k * block + (0 if _on_first(k) else block)
        on[a:a + block] = 1
    return on


def cycle_differences(kpi: np.ndarray, start: int, cycles: int, block: int,
                      settle: int) -> np.ndarray:
    """Per cycle: mean KPI in the ON block minus mean KPI in the OFF block."""
    d = []
    for k in range(cycles):
        a = start + 2 * k * block
        first = kpi[a + settle:a + block]
        second = kpi[a + block + settle:a + 2 * block]
        if len(first) and len(second):
            diff = first.mean() - second.mean()
            d.append(diff if _on_first(k) else -diff)
    return np.asarray(d)


def placebo_sd(kpi_history: pd.Series, block: int, settle: int) -> float:
    k = kpi_history.to_numpy()
    cycles = len(k) // (2 * block)
    return float(np.std(cycle_differences(k, 0, cycles, block, settle), ddof=1))


def design(scm: twin.SCM, kpi_history: pd.Series, kpi: str, var: str, units: dict,
           block: int = 30, settle: int = 15, max_steps: int = 3000, power: float = 0.9,
           detect_fraction: float = 2 / 3, pct_options=(2, 5, 10, 15, 20, 30)) -> dict:
    """Smallest change of `var` (in the direction the twin says lowers risk) whose
    switchback test fits in `max_steps` and has `power` to detect an effect only
    `detect_fraction` as large as the twin predicts (the twin may overestimate)."""
    eff = twin.total_effect(scm, var, kpi)
    sd = placebo_sd(kpi_history, block, settle)
    sign = -1.0 if eff > 0 else 1.0
    options = []
    for pct in pct_options:
        delta = twin.to_model_delta(var, sign * pct, units)
        pred = eff * delta
        cycles = cycles_needed(sd, detect_fraction * pred, power)
        steps = 2 * block * cycles if np.isfinite(cycles) else math.inf
        options.append({"pct": sign * pct, "delta": delta, "predicted_kpi_change": pred,
                        "cycles": cycles, "steps": steps})
    ok = [o for o in options if o["steps"] <= max_steps]
    return {"variable": var, "twin_total_effect": eff, "placebo_sd": sd, "block": block,
            "power": power, "detect_fraction": detect_fraction,
            "settle": settle, "max_steps": max_steps, "options": options,
            "chosen": ok[0] if ok else None}


def analyse(d: np.ndarray, predicted: float, detect_fraction: float = 2 / 3) -> dict:
    """confirmed: the 95% interval excludes 0 on the predicted side.
    no effect: it includes 0 and rules out an effect `detect_fraction` of the prediction.
    opposite: it excludes 0 on the other side. Otherwise inconclusive."""
    est = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    tcrit = stats.t.ppf(0.975, len(d) - 1)
    lo, hi = est - tcrit * se, est + tcrit * se
    p = float(2 * stats.t.sf(abs(est / se), len(d) - 1)) if se > 0 else 0.0
    bound = detect_fraction * predicted
    if lo > 0 or hi < 0:
        verdict = "confirmed" if np.sign(est) == np.sign(predicted) else "opposite"
    else:
        verdict = "no effect" if not (lo <= bound <= hi) else "inconclusive"
    return {"estimate": est, "ci95": [float(lo), float(hi)], "p_value": p,
            "predicted": predicted, "verdict": verdict, "cycles": int(len(d))}


# ------------------------------------------------------------------ decision-focused loop
def posterior_effect(prior_mean: float, prior_sd: float, diffs: np.ndarray,
                     delta: float) -> dict:
    """Combine the twin's belief about a lever's effect (per model unit) with switchback
    measurements (per-cycle KPI differences for a change of `delta`), weighting each by
    its precision. With no usable data the prior is returned unchanged."""
    if len(diffs) < 3 or abs(delta) < 1e-12:
        return {"mean": prior_mean, "sd": prior_sd, "n_cycles": int(len(diffs))}
    est = float(np.mean(diffs)) / delta
    se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs))) / abs(delta)
    if se <= 0:
        return {"mean": est, "sd": 0.0, "n_cycles": int(len(diffs))}
    w0, w1 = 1 / prior_sd ** 2, 1 / se ** 2
    mean = (w0 * prior_mean + w1 * est) / (w0 + w1)
    return {"mean": float(mean), "sd": float(math.sqrt(1 / (w0 + w1))),
            "n_cycles": int(len(diffs)), "measured": est, "measured_se": se}


def next_lever(rec: list[dict], post: dict[str, dict], precise: float = 0.1) -> str | None:
    """Decision-focused choice of the next test. The recommended fix is sized from one
    lever's effect, so that effect is what decides whether the fix hits its target.
    Test the recommended lever until its effect is known to within `precise` (relative
    sd); then the runner-up, and so on. When no lever reaches the target within the
    allowed change, the levers that help most at the maximum change are tested instead
    (found by stress test round 3: a wide prior can talk the twin out of every fix).
    Levers that do not help at all are never tested. Returns None when every candidate
    is already precise."""
    with_fix = [r for r in rec if r["fix"]]
    without = sorted((r for r in rec if not r["fix"]
                      and r.get("rel_reduction_at_max_change", 0.0) > 0.02),
                     key=lambda r: -r["rel_reduction_at_max_change"])
    for r in with_fix + without:
        p = post[r["variable"]]
        if p["sd"] > precise * max(abs(p["mean"]), 1e-9):
            return r["variable"]
    return None
