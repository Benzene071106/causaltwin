"""Browser E2E: every page x 6 viewports x every tab. Fails on a Streamlit exception or
horizontal overflow; prints console errors and failed requests.
Usage: python scripts/qa/e2e_browser.py [BASE_URL] [chromium,firefox]   (needs `pip install playwright`;
set PW_CHROMIUM to a Chromium binary if Playwright's own browsers are not installed)"""
import json, os, sys, time, tempfile
from playwright.sync_api import sync_playwright
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
BROWSERS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["chromium"]
PAGES = ["", "causes", "simulate", "evidence", "data"]
VIEWS = {"1920": (1920, 1080), "1366": (1366, 768), "1280": (1280, 720), "768": (768, 1024), "390": (390, 844), "360": (360, 800)}
results = []
OUT = os.environ.get("QA_OUT", tempfile.mkdtemp(prefix="ct-e2e-"))

def wait_idle(pg, timeout=120):
    t0 = time.time()
    pg.wait_for_selector('[data-testid="stApp"]', timeout=timeout*1000)
    time.sleep(1.0)
    while time.time() - t0 < timeout:
        if pg.locator('[data-testid="stStatusWidget"]').count() == 0 and pg.locator('[data-testid="stSpinner"]').count() == 0:
            time.sleep(0.8)
            if pg.locator('[data-testid="stStatusWidget"]').count() == 0:
                return time.time() - t0
        time.sleep(0.4)
    return None

with sync_playwright() as p:
    for bname in BROWSERS:
        b = getattr(p, bname).launch(**({"executable_path": os.environ["PW_CHROMIUM"]} if bname == "chromium" and os.environ.get("PW_CHROMIUM") else {}))
        for vname, (w, h) in VIEWS.items():
            ctx = b.new_context(viewport={"width": w, "height": h})
            pg = ctx.new_page()
            cons = []
            pg.on("console", lambda m: cons.append(f"{m.type}: {m.text[:160]}") if m.type in ("error",) else None)
            pg.on("pageerror", lambda e: cons.append(f"pageerror: {str(e)[:160]}"))
            failed = []
            pg.on("requestfailed", lambda r: failed.append(r.url[:100]))
            for path in PAGES:
                cons.clear(); failed.clear()
                t0 = time.time(); pg.goto(f"{BASE}/{path}"); dt = wait_idle(pg)
                tabs = pg.locator('[data-testid="stTab"]')
                ntab = tabs.count()
                exc = []
                for i in range(max(ntab, 1)):
                    if ntab:
                        tabs.nth(i).click(); wait_idle(pg, 60)
                    exc += [e.inner_text()[:200] for e in pg.locator('[data-testid="stException"]').all()]
                    ov = pg.evaluate("() => [document.documentElement.scrollWidth, window.innerWidth]")
                    if ov[0] > ov[1] + 1:
                        exc.append(f"HORIZONTAL OVERFLOW tab{i}: {ov}")
                    if vname in ("390", "1366"):
                        pg.screenshot(path=f"{OUT}/{bname}_{vname}_{path or 'diagnosis'}_t{i}.png", full_page=False)
                results.append({"browser": bname, "vp": vname, "page": path or "diagnosis", "load_s": round(dt or -1, 1),
                                "tabs": ntab, "exceptions": exc, "console": list(dict.fromkeys(cons))[:5], "failed": list(dict.fromkeys(failed))[:5]})
                r = results[-1]
                print(f"{bname:8s} {vname:5s} {r['page']:10s} load={r['load_s']:5}s tabs={ntab} exc={len(exc)} console={len(r['console'])} failed={len(r['failed'])}", flush=True)
                for x in exc + r["console"] + r["failed"]: print("    ", x)
            ctx.close()
        b.close()
json.dump(results, open(f"{OUT}/e2e_results.json", "w"), indent=1)
bad = [r for r in results if r["exceptions"]]
print(f"{len(results)} page loads, {len(bad)} with exceptions or overflow; screenshots in {OUT}")
sys.exit(1 if bad else 0)
