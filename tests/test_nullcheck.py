import numpy as np
import pandas as pd
import pytest

from causaltwin.nullcheck import scramble_clock, scrambled_clock_control


def _chain(n=1500, seed=0):
    """a -> b (lag 1) -> c (lag 2); each with its own memory."""
    rng = np.random.default_rng(seed)
    a, b, c = np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(2, n):
        a[t] = 0.5 * a[t - 1] + rng.normal()
        b[t] = 0.4 * b[t - 1] + 0.9 * a[t - 1] + rng.normal()
        c[t] = 0.3 * c[t - 1] + 0.8 * b[t - 2] + rng.normal()
    return pd.DataFrame({"a": a, "b": b, "c": c})


TRUTH = {("a", "b", 1), ("b", "c", 2)}


def _lag_corr_discover(df, tau_max=3, thr=0.2):
    """Tiny stand-in for PCMCI: keep lagged cross-correlations above a threshold."""
    out = set()
    for s in df.columns:
        for t in df.columns:
            if s == t:
                continue
            for lag in range(1, tau_max + 1):
                r = np.corrcoef(df[s].to_numpy()[:-lag], df[t].to_numpy()[lag:])[0, 1]
                if abs(r) > thr:
                    out.add((s, t, lag))
    return out


def test_scramble_keeps_each_series_values_and_rotates_within_bounds():
    df = _chain(500)
    rng = np.random.default_rng(1)
    sdf, offsets = scramble_clock(df, rng)
    for c in df.columns:
        assert sorted(sdf[c]) == sorted(df[c])
        assert 100 <= offsets[c] < 400
        np.testing.assert_allclose(sdf[c].to_numpy(), np.roll(df[c].to_numpy(), offsets[c]))


def test_scramble_is_reproducible_with_seed():
    df = _chain(300)
    a, oa = scramble_clock(df, np.random.default_rng(5))
    b, ob = scramble_clock(df, np.random.default_rng(5))
    assert oa == ob and a.equals(b)


def test_scramble_rejects_too_short_series():
    with pytest.raises(ValueError):
        scramble_clock(pd.DataFrame({"x": [1.0, 2.0]}), np.random.default_rng(0))


def test_real_links_found_and_scrambled_links_not():
    df = _chain()
    res = scrambled_clock_control(df, TRUTH, _lag_corr_discover, n_draws=15, seed=3)
    assert res["real"]["recall"] == 1.0
    assert res["scrambled"]["f1_mean"] < 0.1
    assert res["real_beats_every_draw"] and res["passed"]
    assert len(res["per_draw_f1"]) == 15


def test_control_fails_for_a_method_that_ignores_timing():
    """A 'method' that always returns the truth must fail: its score cannot come from data."""
    df = _chain(400)
    res = scrambled_clock_control(df, TRUTH, lambda d: set(TRUTH), n_draws=5)
    assert res["scrambled"]["f1_mean"] == 1.0
    assert not res["real_beats_every_draw"] and not res["passed"]


def test_control_on_noise_finds_nothing_real():
    rng = np.random.default_rng(9)
    df = pd.DataFrame(rng.normal(size=(800, 3)), columns=["a", "b", "c"])
    res = scrambled_clock_control(df, TRUTH, _lag_corr_discover, n_draws=5)
    assert res["real"]["f1"] == 0.0
    assert not res["passed"]  # nothing to beat: the rule requires real > every draw


def test_committed_run_passed_its_preregistered_rule():
    import json
    from pathlib import Path
    d = json.loads((Path(__file__).resolve().parents[1] / "results" / "scrambled_clock.json").read_text())
    assert d["protocol"] == "docs/scrambled-clock-preregistration.md"
    assert d["settings"]["draws"] == 50 and d["settings"]["seed"] == 7100
    for r in d["regimes"]:
        assert r["scrambled"]["f1_mean"] <= 0.10
        assert r["real"]["f1"] > r["scrambled"]["f1_max"]
        assert r["passed"] and len(r["per_draw_f1"]) == 50
