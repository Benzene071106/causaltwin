import numpy as np

from causaltwin.drone.ulog import Series, to_grid


def test_grid_means_fast_and_holds_slow():
    fast = Series(np.arange(0, 2, 0.01), np.arange(200, dtype=float))  # 100 Hz ramp
    slow = Series(np.array([0.0, 0.5, 1.0, 1.5]), np.array([1.0, 2.0, 3.0, 4.0]))  # 2 Hz
    g = to_grid({"fast": fast, "slow": slow}, hz=10, t0=0.0, t1=1.5)
    assert len(g) == 15
    # first cell [0, 0.1) holds fast samples 0..9 -> mean 4.5
    assert np.isclose(g["fast"].iloc[0], 4.5)
    # slow: cell [0.5, 0.6) has the 0.5 s sample; cells after it hold 2.0 until 1.0 s
    assert g["slow"].iloc[5] == 2.0 and g["slow"].iloc[9] == 2.0 and g["slow"].iloc[10] == 3.0


def test_grid_never_uses_future_samples():
    # a step at t = 1.0 must not appear in any cell that ends at or before 1.0 s
    s = Series(np.array([0.0, 1.0]), np.array([0.0, 10.0]))
    g = to_grid({"x": s}, hz=10, t0=0.0, t1=1.5)
    assert (g.loc[g.index <= 1.0, "x"] == 0.0).all()
    assert (g.loc[g.index > 1.05, "x"] == 10.0).all()
