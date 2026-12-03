"""Regressions from the 3 Dec stress test of the upload path (Data > Your data & events).

Each test failed on main before the fix:
  1. a KPI far from zero (no failure column) made the failure model flat, so every
     upload answered "call maintenance" with a 0.0% failure risk;
  2. a lever with a negative mean level had its % change applied in the wrong direction;
  3. a failure column holding counts (0..3) gave a generic "analysis failed" message;
  4. one or two failures gave a confident fix learned from nothing;
  5. data where no link between two variables survives crashed the page ("All discovered links").
Test 6 guards section rendering under concurrent visitors (defensive; see the PR notes).
"""
import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from causaltwin import events, pipeline, twin

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = 1500


def lever_kpi(lever_offset=5.0, kpi_offset=50.0, seed=0, gain=0.8):
    """kpi_t = 0.5 kpi_{t-1} + gain * lever_{t-1} + noise: the lever is a real cause."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(T)
    k = np.zeros(T)
    for t in range(1, T):
        k[t] = 0.5 * k[t - 1] + gain * x[t - 1] + 0.3 * rng.standard_normal()
    return pd.DataFrame({"lever": x + lever_offset, "kpi": k + kpi_offset,
                         "z": rng.standard_normal(T)})


# ---------------------------------------------------------------- 1 failure model scale
@pytest.mark.parametrize("offset", [0.0, 50.0, -300.0, 1e4])
def test_failure_model_does_not_depend_on_the_kpi_level(offset):
    rng = np.random.default_rng(1)
    k = pd.Series(rng.standard_normal(T))
    y = (k > k.quantile(0.9)).astype(int)          # perfectly separated: the penalised path
    base = twin.fit_failure(k, y)
    moved = twin.fit_failure(k + offset, y)
    assert moved.b1 > 0
    np.testing.assert_allclose(moved.prob(k + offset), base.prob(k), atol=1e-6)
    np.testing.assert_allclose(moved.prob(k + offset + 1), base.prob(k + 1), atol=1e-6)


def test_failure_model_unchanged_when_mle_converges():
    """Overlapping classes: plain maximum likelihood, standardising must not change it."""
    rng = np.random.default_rng(2)
    k = pd.Series(rng.standard_normal(T) * 3 + 20)
    y = pd.Series((rng.random(T) < 1 / (1 + np.exp(-(k - 22)))).astype(int))
    fm = twin.fit_failure(k, y)
    assert abs(fm.b1 - 1.0) < 0.25 and abs(-fm.b0 / fm.b1 - 22) < 1.0


def test_upload_with_kpi_far_from_zero_finds_the_real_lever():
    r = pipeline.analyse(lever_kpi(), "kpi", ["lever", "z"])
    assert r["plan"]["kind"] == "single"
    best = r["recommendation"][0]
    assert best["variable"] == "lever" and best["fix"]["pct"] < 0    # lever raises the KPI: reduce it
    assert 0.08 < best["fix"]["p_fail_before"] < 0.12                  # derived label = top 10%
    assert r["sentence"].startswith("Reducing lever")


# ---------------------------------------------------------------- 2 negative levels
def test_physical_units_nominal_is_positive_for_negative_levels():
    u = events.physical_units(pd.DataFrame({"a": [-5.0, -6.0, -4.0], "b": [0.0, 0.0, 0.0]}))
    assert u["a"]["nominal"] == pytest.approx(5.0)
    assert u["b"]["nominal"] == 1.0


@pytest.mark.parametrize("lever_offset", [5.0, -5.0])
def test_fix_direction_does_not_flip_with_the_sign_of_the_lever_level(lever_offset):
    r = pipeline.analyse(lever_kpi(lever_offset=lever_offset), "kpi", ["lever", "z"])
    best = r["recommendation"][0]
    assert best["variable"] == "lever"
    assert best["fix"]["pct"] < 0                      # physically lower the lever
    assert r["sentence"].startswith("Reducing lever")
    assert twin.to_model_delta("lever", best["fix"]["pct"], r["units"]) < 0


# ---------------------------------------------------------------- 3-4 failure labels
def test_failure_column_with_counts_gives_a_readable_error():
    f = lever_kpi().assign(failure=np.arange(T) % 4)
    with pytest.raises(ValueError, match="must hold 0 .* or 1"):
        pipeline.analyse(f, "kpi", ["lever", "z"])


@pytest.mark.parametrize("n_fail", [1, 4])
def test_too_few_failures_rejected(n_fail):
    fail = np.zeros(T, dtype=int)
    fail[np.linspace(100, T - 100, n_fail).astype(int)] = 1
    with pytest.raises(ValueError, match="At least 5"):
        pipeline.analyse(lever_kpi().assign(failure=fail), "kpi", ["lever", "z"])


def test_five_failures_are_enough_to_run():
    fail = np.zeros(T, dtype=int)
    fail[[200, 500, 800, 1100, 1400]] = 1
    r = pipeline.analyse(lever_kpi().assign(failure=fail), "kpi", ["lever", "z"])
    assert not r["failure_derived"]


# ---------------------------------------------------------------- 5 page with no links
def test_your_data_page_survives_data_without_links(monkeypatch):
    real = pipeline.analyse

    def only_self_links(*a, **k):
        r = real(*a, **k)
        r["edges"] = [e for e in r["edges"] if e["self_lag"]]
        return r

    monkeypatch.setattr(pipeline, "analyse", only_self_links)
    st.cache_resource.clear()
    try:
        at = AppTest.from_file(str(ROOT / "views" / "sections" / "your_data.py"), default_timeout=300).run()
        assert not at.exception, [e.message for e in at.exception]
        assert any("No links between different variables" in c.value for c in at.caption)
    finally:
        st.cache_resource.clear()


# ---------------------------------------------------------------- 6 concurrent visitors
def test_sections_render_concurrently_without_clobbering_each_other(tmp_path, monkeypatch):
    """runpy.run_path registers sys.modules['__section__'] and deletes it on exit, and the
    "embedded" flag was one global for all visitors. Sections must run side by side safely."""
    import sys
    import threading
    import time

    from ctui import components as C

    (tmp_path / "slow.py").write_text(
        "import time\nfrom ctui import components as C\n"
        "assert C._is_embedded()\ntime.sleep(0.02)\nassert C._is_embedded()\n"
        "OUT.append(__name__)\n")
    monkeypatch.setattr(C, "SECTIONS", tmp_path)
    out, errors = [], []
    import builtins
    monkeypatch.setattr(builtins, "OUT", out, raising=False)

    def visitor():
        try:
            for _ in range(5):
                C.run_section("slow")
                assert not C._is_embedded()
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=visitor) for _ in range(12)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:3]
    assert len(out) == 60 and set(out) == {"__section__"}
    assert "__section__" not in sys.modules
    assert time.perf_counter() - t0 < 30
