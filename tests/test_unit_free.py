"""Uploads: the recommended lever must not depend on the unit or zero point a column is
logged in, and zero-centred (z-scored) columns must still get a fix.
Red-team 4 Dec: logging lever b in kelvin flipped the answer from a to b; a z-scored file
got 'Call maintenance' although both levers work."""
import numpy as np
import pandas as pd

from causaltwin import events, pipeline, twin


def plant(seed=0, T=3000):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(T + 50, 3))
    a, b, y = np.full(T + 50, 10.), np.full(T + 50, 10.), np.full(T + 50, 50.)
    for t in range(1, T + 50):
        a[t] = 10 + .7 * (a[t - 1] - 10) + e[t, 0]
        b[t] = 10 + .7 * (b[t - 1] - 10) + e[t, 1]
        y[t] = 50 + .5 * (y[t - 1] - 50) + 1.5 * (a[t - 1] - 10) + 1.0 * (b[t - 1] - 10) + e[t, 2]
    df = pd.DataFrame({"a": a[50:], "b": b[50:], "y": y[50:]})
    p = 1 / (1 + np.exp(-(-3 + (df.y - 50))))
    df["failure"] = (np.random.default_rng(seed + 9).uniform(size=len(df)) < p).astype(int)
    return df


def pick(r):
    return next(x for x in r["recommendation"] if x["fix"])["variable"]


def test_unit_change_never_silently_flips_the_lever():
    """The unit-free answer (smallest move in SDs) is the same in every unit. When the
    smallest-% lever differs from it, both are reported (unit_sensitive), never one silently."""
    df = plant()
    base = pipeline.analyse(df, "y", ["a", "b"], ["a", "b"])
    assert pick(base) == "a" and base["unit_sensitive"] is None
    for f in (lambda d: d.assign(b=d.b + 273.15), lambda d: d.assign(a=d.a * 1000),
              lambda d: d.assign(a=d.a * 9 / 5 + 32), lambda d: d.assign(a=d.a + 500)):
        r = pipeline.analyse(f(df), "y", ["a", "b"], ["a", "b"])
        if pick(r) != "a":
            assert r["unit_sensitive"]["smallest_sd"]["variable"] == "a"


def test_zscored_file_gets_a_fix_in_sd():
    df = plant()
    z = df.copy()
    for c in ("a", "b", "y"):
        z[c] = (z[c] - z[c].mean()) / z[c].std()
    r = pipeline.analyse(z, "y", ["a", "b"], ["a", "b"])
    assert r["plan"]["kind"] == "single" and r["units"]["a"]["basis"] == "sd"
    assert "SD" in r["sentence"] and "%" not in r["sentence"].split("predicted")[0]


def test_physical_units_basis():
    u = events.physical_units(pd.DataFrame({"pos": [1.0, 2, 3], "cross": [-1.0, 0, 1], "neg": [-5.0, -6, -7]}))
    assert u["pos"]["basis"] == "pct" and u["neg"]["basis"] == "pct" and u["cross"]["basis"] == "sd"
    assert u["neg"]["nominal"] == 6.0 and u["cross"]["nominal"] == u["cross"]["sd"]


def test_move_text_and_size():
    u = {"p": {"nominal": 10.0, "scale": 1.0, "sd": 2.0, "basis": "pct"},
         "s": {"nominal": 2.0, "scale": 1.0, "sd": 2.0, "basis": "sd"},
         "sim": {"nominal": 75.0, "scale": 5.0, "unit": "%"}}
    assert twin.move_text("p", -10, u) == "10.0% (0.50 SD)"
    assert twin.move_text("s", 50, u) == "1 (0.50 SD)"
    assert twin.move_text("sim", -10, u) == "10.0%"          # simulator text unchanged
    assert twin.move_size("p", -10, u) == 0.5 and twin.move_size("sim", -10, u) == 10
