"""Drive every control of the app through Streamlit's test runner, in both regimes,
and fail on any exception. Run after every merge (integration check).
Usage: python scripts/drive_app.py"""
import itertools
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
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
    # what-if sliders: corners and centre of each, one at a time
    for i in range(4):
        s = at.slider[i]
        lo, hi = s.min, s.max
        for v in (lo, 0 if lo < 0 < hi else lo, hi):
            at.slider[i].set_value(v).run()
            check(at, f"r{regime} slider {s.label}={v}")
        at.slider[i].set_value(0 if lo < 0 < hi else lo).run()
    # recommendation target across its range, then the simulator check
    tgt = at.slider[4]
    for v in range(int(tgt.min), int(tgt.max) + 1, 10):
        at.slider[4].set_value(v).run()
        check(at, f"r{regime} target {v}")
        if at.button and not at.button[0].disabled:
            at.button[0].click().run()
            check(at, f"r{regime} simulator check at {v}")
    # failure-event picker: first, middle, last
    sb = at.selectbox[0]
    opts = list(sb.options)
    for o in {opts[0], opts[len(opts) // 2], opts[-1]}:
        at.selectbox[0].set_value(o).run()
        check(at, f"r{regime} failure {o}")
# AI4I machines: every machine
mach = at.selectbox[1]
for o in list(mach.options):
    at.selectbox[1].set_value(o).run()
    check(at, f"ai4i {o}")
# cost panel number inputs: zero and large values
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
print(f"{n} interactions, {len(errors)} errors, {time.perf_counter() - t0:.0f} s")
for e in errors[:10]:
    print(e)
sys.exit(1 if errors else 0)
