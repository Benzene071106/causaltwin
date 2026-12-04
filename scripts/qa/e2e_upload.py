"""Browser E2E for 'Data > Your data & events': uploads good, broken, hostile and oversized
files through the real file uploader and checks the outcome of each. Exits 1 on any failure.
Usage: python scripts/qa/e2e_upload.py [BASE_URL]   (app must be running; needs playwright,
numpy, pandas; set PW_CHROMIUM to a Chromium binary if Playwright's browsers are not installed)"""
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
D = tempfile.mkdtemp(prefix="ct-upload-")


def make_files():
    rng = np.random.default_rng(0)
    n = 400
    ts = pd.date_range("2026-01-01", periods=n, freq="min").astype(str)
    a = rng.normal(size=n).cumsum()
    b = np.r_[0, a[:-1]] * 0.8 + rng.normal(size=n)
    good = pd.DataFrame({"timestamp": ts, "<img src=x onerror=alert(1)>": a, "temp_°C_温度": b,
                         "noise": rng.normal(size=n)})
    good.to_csv(f"{D}/good_xss.csv", index=False)
    g = good.copy()
    g.iloc[10:60, 1] = np.nan
    g["const"] = 5
    g.to_csv(f"{D}/nan_const.csv", index=False)
    open(f"{D}/empty.csv", "wb").close()
    open(f"{D}/binary.csv", "wb").write(bytes(range(256)) * 50)
    open(f"{D}/few_rows.csv", "w").write("timestamp,a,b\n2026-01-01,1,2\n2026-01-02,3,4\n")
    open(f"{D}/events_badcols.csv", "w").write("when,what\n2026-01-01 00:05,m\n")
    open(f"{D}/notcsv.txt", "w").write("hello")
    big = pd.DataFrame(rng.normal(size=(140000, 8)), columns=list("abcdefgh"))
    big.insert(0, "timestamp", pd.date_range("2026", periods=140000, freq="s").astype(str))
    big.iloc[:50000].to_csv(f"{D}/rows50k_9mb.csv", index=False)
    big.to_csv(f"{D}/big25mb.csv", index=False)
    import shutil
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "..", "data", "ai4i2020.csv"), f"{D}/ai4i_raw.csv")
    wide = pd.DataFrame(rng.normal(size=(500, 12)).cumsum(0), columns=[f"s{i}" for i in range(12)])
    wide.insert(0, "Timestamp", pd.date_range("2026", periods=500, freq="min").astype(str))
    wide.to_csv(f"{D}/wide12.csv", index=False)


# (sensor file, event file, text that must appear on the page)
CASES = [
    ("good_xss.csv", None, "Recommendation"),
    ("nan_const.csv", None, "missing values filled by linear interpolation"),
    ("empty.csv", None, "The sensor file is empty."),
    ("binary.csv", None, "not a text CSV"),
    ("few_rows.csv", None, "needs at least 100 samples"),
    ("good_xss.csv", "events_badcols.csv", "The event file needs columns"),
    ("rows50k_9mb.csv", None, "Using the first 2,000 rows"),
    ("ai4i_raw.csv", None, "Column 'Product ID' not analysed: it holds text"),
    ("wide12.csv", None, "choose up to 10 to analyse"),
    ("big25mb.csv", None, "File must be 10.0MB or smaller"),
    ("notcsv.txt", None, "files are not allowed"),
]


def idle(pg, t=300):
    t0 = time.time()
    time.sleep(1.5)
    while time.time() - t0 < t:
        if pg.locator('[data-testid="stStatusWidget"]').count() == 0:
            time.sleep(1.5)
            if pg.locator('[data-testid="stStatusWidget"]').count() == 0:
                return
        time.sleep(0.4)


def main():
    make_files()
    failures, dialogs = [], []
    with sync_playwright() as p:
        exe = os.environ.get("PW_CHROMIUM")
        b = p.chromium.launch(**({"executable_path": exe} if exe else {}))
        for sens, ev, expect in CASES:
            ctx = b.new_context(viewport={"width": 1366, "height": 900})
            pg = ctx.new_page()
            pg.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
            pg.goto(BASE + "/data")
            idle(pg)
            pg.get_by_text("Upload my own CSV files").click()
            idle(pg)
            ups = pg.locator('[data-testid="stFileUploaderDropzoneInput"]')
            ups.nth(0).set_input_files(f"{D}/{sens}")
            if ev:
                ups.nth(1).set_input_files(f"{D}/{ev}")
            idle(pg)
            main_text = pg.locator('[data-testid="stMain"]').inner_text()
            exc = pg.locator('[data-testid="stException"]').count()
            injected = pg.evaluate("() => document.querySelectorAll('img[src=\"x\"]').length")
            ok = expect.lower() in main_text.lower() and exc == 0 and injected == 0
            print(f"{'PASS' if ok else 'FAIL'}  {sens:18s} {ev or '':20s} expects {expect!r}"
                  + ("" if ok else f"  (exceptions={exc}, injected={injected})"))
            if not ok:
                failures.append(sens)
            ctx.close()
        b.close()
    if dialogs:
        print("FAIL: script dialogs opened:", dialogs)
        failures.append("dialog")
    print(f"{len(CASES) - len(failures)}/{len(CASES)} upload cases passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
