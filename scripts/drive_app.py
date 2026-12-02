"""Drive every control of every page through Streamlit's test runner, in both regimes,
and fail on any exception. Run after every merge (integration check).
Usage: python scripts/drive_app.py"""
import itertools
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
errors, n = [], 0


def check(at, what):
    global n
    n += 1
    if at.exception:
        errors.append((what, [e.message for e in at.exception]))


t0 = time.perf_counter()
at = AppTest.from_file(APP, default_timeout=180).run()
check(at, "start")
for regime in (0, 1):
    at.radio(key="regime").set_value(regime).run()
    check(at, f"regime {regime}")
    for p in sorted((ROOT / "views").glob("*.py")):
        at.switch_page(p.relative_to(ROOT).as_posix()).run()
        check(at, f"r{regime} page {p.name}")

    # what-if sliders: corners and centre of each, one at a time, then the simulator check
    at.switch_page("views/simulate.py").run()
    wi = [sl.key for sl in at.slider if sl.key and sl.key.startswith("wi_")]
    for k in wi:
        s = at.slider(key=k)
        lo, hi = s.min, s.max
        for v in (lo, 0.0, hi):
            at.slider(key=k).set_value(v).run()
            check(at, f"r{regime} slider {k}={v}")
        at.slider(key=k).set_value(0.0).run()
    at.slider(key="wi_load").set_value(-10.0).run()
    for b in at.button:
        if b.label.startswith("Check this prediction") and not b.disabled:
            b.click().run()
            check(at, f"r{regime} simulator check")

    # recommendation target across its range (same page, second tab)
    tgt = next(sl for sl in at.slider if sl.label.startswith("Target"))
    for v in range(int(tgt.min), int(tgt.max) + 1, 10):
        next(sl for sl in at.slider if sl.label.startswith("Target")).set_value(v).run()
        check(at, f"r{regime} target {v}")

    # failure-event picker (first, middle, last) and every dynamic-graph window
    at.switch_page("views/causes.py").run()
    opts = list(at.selectbox(key=f"cf_{regime}").options)
    for o in {opts[0], opts[len(opts) // 2], opts[-1]}:
        at.selectbox(key=f"cf_{regime}").set_value(o).run()
        check(at, f"r{regime} failure {o}")
    for o in range(len(at.select_slider[0].options)):
        at.select_slider[0].set_value(o).run()
        check(at, f"r{regime} window {o}")

# AI4I machines: every machine; simulated data: empty and full sensor selection
at.switch_page("views/data.py").run()
for o in list(at.selectbox[0].options):
    at.selectbox[0].set_value(o).run()
    check(at, f"ai4i {o}")
for sel in ([], list(at.multiselect[0].options)):
    at.multiselect[0].set_value(sel).run()
    check(at, f"sensors {len(sel)}")

# cost panel number inputs on the main page: zero and large values
at.switch_page("views/diagnosis.py").run()
for i, v in itertools.product(range(len(at.number_input)), (0, 1e6)):
    if at.number_input[i].disabled:
        continue
    try:
        at.number_input[i].set_value(v).run()
        check(at, f"number {i}={v}")
    except Exception as e:  # out-of-range values are rejected by the widget itself
        n += 1
        if "min" not in str(e) and "max" not in str(e):
            errors.append((f"number {i}={v}", [str(e)]))

# icon-only sidebar on and off
at.button(key="collapse_sidebar").click().run()
check(at, "compact on")
at.button(key="expand_sidebar").click().run()
check(at, "compact off")
print(f"{n} interactions, {len(errors)} errors, {time.perf_counter() - t0:.0f} s")
for e in errors[:10]:
    print(e)
sys.exit(1 if errors else 0)
