"""Scrambled-clock control for causal discovery.

Every sensor is rotated in time by its own random offset. Each series keeps its
values and its autocorrelation, but the timing *between* sensors is destroyed, so a
discovery method that earns its score from cross-sensor timing should find almost
nothing. This is the whole-graph counterpart of `refute.placebo_time_shift`.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd

Edge = tuple[str, str, int]


def scramble_clock(df: pd.DataFrame, rng: np.random.Generator,
                   lo_frac: float = 0.2, hi_frac: float = 0.8) -> tuple[pd.DataFrame, dict]:
    """Rotate each column by an independent offset in [lo_frac, hi_frac] of its length."""
    n = len(df)
    if n < 10:
        raise ValueError("series too short to scramble")
    lo, hi = max(int(n * lo_frac), 1), max(int(n * hi_frac), 2)
    if hi <= lo:
        raise ValueError("series too short to scramble")
    out, offsets = {}, {}
    for c in df.columns:
        k = int(rng.integers(lo, hi))
        offsets[c] = k
        out[c] = np.roll(df[c].to_numpy(), k)
    return pd.DataFrame(out, index=df.index), offsets


def _f1(found: set[Edge], truth: set[Edge]) -> dict:
    tp = len(found & truth)
    p = tp / len(found) if found else 0.0
    r = tp / len(truth) if truth else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "n_found": len(found), "true_found": tp}


def scrambled_clock_control(df: pd.DataFrame, truth: Iterable[Edge],
                            discover: Callable[[pd.DataFrame], set[Edge]],
                            n_draws: int = 50, seed: int = 7100,
                            max_mean_f1: float = 0.10) -> dict:
    """Score `discover` on the real data and on `n_draws` scrambled copies.

    `discover(frame) -> set of (source, target, lag)` cross-links (no self-lags).
    Passes if the scrambled mean F1 <= max_mean_f1 and the real F1 beats every draw."""
    truth = set(truth)
    real = _f1(discover(df), truth)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        sdf, _offsets = scramble_clock(df, rng)
        draws.append(_f1(discover(sdf), truth))
    f1s = np.array([d["f1"] for d in draws])
    found = np.array([d["n_found"] for d in draws])
    mean_f1 = float(f1s.mean()) if len(f1s) else 0.0
    max_f1 = float(f1s.max()) if len(f1s) else 0.0
    beats_all = bool(real["f1"] > max_f1)
    return {
        "real": real,
        "scrambled": {"draws": n_draws, "f1_mean": mean_f1, "f1_max": max_f1,
                      "links_claimed_mean": float(found.mean()) if len(found) else 0.0,
                      "links_claimed_max": int(found.max()) if len(found) else 0,
                      "true_links_found_mean": float(np.mean([d["true_found"] for d in draws])) if draws else 0.0},
        "rule": {"max_mean_f1": max_mean_f1, "real_must_beat_every_draw": True},
        "real_beats_every_draw": beats_all,
        "passed": bool(mean_f1 <= max_mean_f1 and beats_all),
        "per_draw_f1": [round(float(x), 4) for x in f1s],
    }
