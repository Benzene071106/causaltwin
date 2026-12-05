# CausalTwin QA, stress and security report

> **Dated record.** Passes below are kept as they were run (2 and 3 Dec). Since then: the live Render site was redeployed and checked on 4 Dec; uploads are now capped at 2,000 rows x 10 columns; the current test count and app-driver result are in the README (Stress tests → App).

Date: 2 Dec 2026. Scope: the Streamlit app in this repository (5 pages, 12 tabs). Everything below was run
on a local server (4 CPU cores, Python 3.12, Streamlit 1.67). The deployed Render instance could not be
reached from the test machine (its network policy blocks the host), so **no number here was measured on Render**.

## Verdict

Ready for a hackathon demo with light traffic, not for production SaaS. All crashes found were fixed.
Two limits remain: the server is CPU-bound on one core (about 2 page renders per second locally), and
memory reaches about 490 MB at 25 concurrent sessions, close to the 512 MB of Render's free plan.

## Feature inventory

| Area | What was exercised |
|---|---|
| Sidebar | 5 nav links, regime radio (2 values), method popover, icon-only collapse and expand, source link |
| Diagnosis | problem, why, smallest fix, 90% range, charts |
| Causes | 3 tabs: discovered graph, failure explanation picker, dynamic graph windows |
| Simulate & fix | what-if sliders (every slider at min, 0, max), simulator check button, target slider 10 to 90% |
| Evidence | 3 tabs: benchmark, next experiment, Tennessee Eastman |
| Data | 4 tabs: your data and events (2 CSV uploaders, half-life slider, KPI, levers, exogenous pickers, 2 downloads), live monitor (step +100, +500, reset, play), simulated machine, AI4I |
| Server endpoints | `/_stcore/stream` (websocket), `/_stcore/upload_file`, `/_stcore/health`, `/_stcore/host-config`, `/_stcore/metrics`, `/media`, static files |

There is no database, no login and no REST API: Streamlit serves everything over one websocket.

## Tests executed

| Suite | Cases | Result |
|---|---:|---|
| `pytest -q` (unit + AppTest integration) | 82 | 74 passed, 8 skipped (need xgboost/shap) |
| `scripts/drive_app.py` (every control, both regimes) | 109 interactions | 0 errors |
| Upload fuzzing of the data pipeline (now in `tests/test_upload_robustness.py`) | 28 inputs | 9 crashed before the fix, 0 after |
| `scripts/qa/e2e_browser.py`, Chromium, 6 viewports (1920, 1366, 1280, 768, 390, 360 px) | 30 page loads, 78 tab views | 0 exceptions, 0 horizontal overflow |
| `scripts/qa/e2e_upload.py`, real uploads in Chromium | 9 | 9 passed |
| Security probes (traversal, XSRF, XSS, CVEs, secrets, debug messages) | 8 | see below |
| Load ramp, `scripts/qa/ws_load.py` | 6 levels | see below |

Firefox and Edge were not tested: Firefox is not installed on the test machine. Edge uses the same engine
as Chromium, so the Chromium results are a strong but not complete proxy.

## Bugs found and fixed

| # | Pri | Bug | Root cause | Fix |
|---|---|---|---|---|
| 1 | P0 | Raw stack trace for an empty, binary, Latin-1 or semicolon CSV | `pd.read_csv` errors were not caught | `validate.read_csv`: encoding fallback, separator sniffing, readable errors |
| 2 | P0 | Stack trace for files with gaps (NaN), infinities, constant or huge columns | PCMCI and the failure model reject such data | `validate.clean_frame`: interpolate gaps, drop unusable columns, report every repair on the page |
| 3 | P0 | Stack trace for under 4 rows; nonsense "answers" for 20 rows | no minimum length | at least 100 samples required, with an explanation |
| 4 | P0 | Stack trace when the event file lacks `timestamp`/`event`, or time zones differ between files | KeyError, tz-aware vs naive comparison | column check, all timestamps normalised to UTC |
| 5 | P1 | 300 event types made 300 model inputs before the size check | check ran after the expensive step | at most 12 event types, checked first |
| 6 | P1 | After uploading a CSV, no levers were selected ("Pick at least one lever") | widget state kept the demo's choices, which the new columns invalidated | widget keys include the column set, so defaults apply to each new file |
| 7 | P1 | Every visit to the Data page re-learned the live twin (2 s of CPU per visitor) | the monitor was built per session | learned once per server (`cache_resource`), each session gets a cheap independent copy (`LiveMonitor.fresh`) |
| 8 | P1 | Upload limit was Streamlit's default 200 MB on a 512 MB server | no `server.maxUploadSize` | 10 MB limit; rows beyond 6,000 are not even parsed |
| 9 | P2 | Unbounded cache of uploaded analyses | `cache_resource` without limits | at most 8 entries, 1 h TTL |
| 10 | P2 | Visitors saw full stack traces with server paths | Streamlit default `showErrorDetails = full` | `type` only; full traces stay in the server log |

Every fix has a regression test (`tests/test_upload_robustness.py`, `tests/test_live.py::test_fresh_*`,
`scripts/qa/e2e_upload.py`).

## Load test (local, server time from request to `script_finished`)

Each virtual user opens the websocket and renders all 5 pages in turn. Seconds.

**Before the fix**

| Users | Avg | p50 | p90 | p95 | p99 | Req/s | Failed | Data page p50 | Peak RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.7 | 0.4 | 2.1 | 2.1 | 2.1 | 1.4 | 0 | 2.1 | 325 MB |
| 5 | 8.6 | 2.0 | 35.9 | 36.1 | 36.2 | 0.6 | 0 | 35.9 | 353 MB |
| 10 | 17.5 | 4.0 | 72.7 | 73.4 | 74.3 | 0.6 | 0 | 72.7 | 402 MB |
| 25 | 45.3 | 12.2 | 182.3 | 183.3 | 185.6 | 0.5 | 0 | 182.3 | 513 MB |
| 50 | 82.0 | 25.6 | 308.8 | 310.8 | 317.1 | 0.6 | 0 | 308.8 | 707 MB |
| 100 | not run: the Data page would exceed the 300 s timeout |

**After the fix**

| Users | Avg | p50 | p90 | p95 | p99 | Req/s | Failed | Data page p50 | Peak RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.2* | 0.7 | 6.1* | 6.1* | 6.1* | 0.5 | 0 | 6.1* | 310 MB |
| 5 | 1.7 | 1.9 | 2.4 | 2.6 | 3.0 | 2.8 | 0 | 1.9 | 339 MB |
| 10 | 3.0 | 3.1 | 3.9 | 4.5 | 5.6 | 3.0 | 0 | 3.3 | 387 MB |
| 25 | 8.5 | 8.9 | 10.7 | 10.8 | 14.3 | 2.8 | 0 | 9.7 | 492 MB |
| 50 | 22.9 | 23.2 | 29.5 | 36.8 | 41.7 | 2.1 | 0 | 16.8 | 687 MB |
| 100 | 52.6 | 54.7 | 67.5 | 72.8 | 84.7 | 1.8 | 0 | 35.5 | 809 MB |

\* first request after a server start fills the caches (cold start).

Findings:
- 0 failed requests and 0 timeouts at every level, before and after.
- The server uses one core at about 100% under load: Streamlit runs every session in one Python process,
  so throughput stays near 2 to 3 page renders per second however many users arrive.
- Memory grows about 7 MB per concurrent session and does not drop back after sessions end (Python keeps
  freed memory). A second 50-user run peaked at 821 MB, and 100 users peaked at 809 MB, so this is a high-water mark,
  not an unbounded leak.
- **Estimated maximum on Render free (512 MB, 0.1 CPU):** about 20 concurrent sessions before memory runs
  out (inferred from the local memory curve), and page renders roughly 10 times slower than locally
  (a guess based on the CPU share, not measured).

## Security

| Check | Result |
|---|---|
| XSS through uploaded column names (`<img src=x onerror=alert(1)>`) | escaped everywhere; no injected element, no dialog |
| Path traversal on `/app/static`, `/media`, encoded variants | 400 Bad Request |
| Upload without XSRF token | 403 |
| Upload size and type | over 10 MB rejected; non-CSV types rejected by the uploader |
| Dependencies (`pip-audit -r requirements.txt`) | no known vulnerabilities |
| Secrets in the repository | none found |
| Debug-only websocket messages (shutdown) | ignored in production mode |
| SQL injection, authentication, authorization | not applicable: no database and no login |
| **Open:** any visitor can send Streamlit's `clear_cache` message, which empties the caches for everyone and costs about 6 s of recompute locally | framework behaviour (`AppSession._handle_clear_cache_request`); needs a proxy to filter, not worth it for a demo |
| **Open:** no CSP, X-Frame-Options or HSTS headers from the app | Streamlit cannot set them; Render adds HTTPS |

## Responsive and UI

No horizontal overflow and no exception on any page or tab at 1920, 1366, 1280, 768, 390 and 360 px.
The dark theme is consistent. On phones, the stat cards stack in one column and keep their desktop
height, leaving some empty space (P3, not fixed). Opening a page by its URL directly (for example `/evidence`) logs a
404 for `/evidence/_stcore/health` in the console; Streamlit retries at the root and the page works (P3, framework).

## Remaining known issues

1. Render itself was not tested from here. After merging, open each page once on Render and upload
   one demo CSV.
2. About 20 concurrent sessions on the free plan (memory), and one CPU core. For judging traffic this is
   enough; for a real product it needs a paid instance or several workers.
3. One upload analysis of 6,000 rows x 16 columns takes about 18 s locally and blocks the shared process
   while it runs.
4. `clear_cache` is open to any visitor, and security headers are missing (see above).
5. Firefox and Edge are untested.

---

# Pass 3 (3 Dec 2026, main 4513655)

Same local machine type (4 cores, Streamlit 1.67). Production was checked with **one** browser session only.

## What ran

| Check | Result |
|---|---|
| `pytest` | 227 passed, 8 skipped (xgboost/shap not installed) |
| `scripts/drive_app.py` | 109 interactions, 0 errors |
| `scripts/qa/e2e_browser.py`, Chromium, 6 viewports | 30 page loads, 0 exceptions, 0 horizontal overflow |
| `pip-audit -r requirements.txt` | no known vulnerabilities |
| Secret scan (Gemini/Anthropic/GitHub key patterns) | none in the repository |
| Production, 1 session (Evidence page) | loads; **runs older code than main** (see below) |

Firefox and Edge were not tested (not installed). The two console 404s on every non-home page are Streamlit
probing `/<page>/_stcore/health` before the root path; they are the framework's, harmless, and not ours to fix.

## Finding 1 (P0, resolved 4 Dec by a redeploy): the live site was behind main

On 3 Dec ~17:40 UTC the Evidence page on causaltwin.onrender.com still showed the wording PR #25 removed:
"200 fresh simulated machines" (main: one plant, 200 noise draws; 196/200 on different plants) and
"Real data: AI4I 2020" (main: synthetic dataset). Fix: Render dashboard, Manual Deploy, latest commit.

## Finding 2 (P1, fixed): memory over the free plan's 512 MB

Not a leak. Streamlit keeps a closed tab's session for 120 s (`server.disconnectedSessionTTL`) so it can
reconnect; each holds ~4-5 MB. Sequential single visits grew RSS 296 to 345 MB, and it fell back to ~320 MB
once the 120 s passed. Back-to-back waves of 25 visitors plateaued at **591 MB**. With the hold cut to 30 s
the same waves plateau at **475 MB**. Fix: `disconnectedSessionTTL = 30` in `.streamlit/config.toml`,
guarded by `tests/test_app.py::test_server_config_fits_free_plan`. Cost: a visitor whose connection drops
for more than 30 s starts a fresh session.

## Load ramp (local, each user renders all 5 pages, seconds, 120 s hold)

| Users | Avg | p50 | p90 | p95 | p99 | Renders/s | Failed | Peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.2 | 0.5 | 5.7 | 5.7 | 5.7 | 0.5 | 0 | 297 MB |
| 5 | 3.9 | 2.4 | 8.0 | 8.0 | 8.1 | 1.3 | 0 | 330 MB |
| 10 | 6.3 | 5.4 | 9.3 | 9.4 | 12.5 | 1.6 | 0 | 371 MB |
| 25 | 13.5 | 14.1 | 19.0 | 19.4 | 21.9 | 1.8 | 0 | 483 MB |
| 50 | 27.2 | 30.0 | 36.6 | 40.4 | 44.1 | 1.8 | 0 | 660 MB |
| 100 (30 s hold) | 71.9 | 73.5 | 109.6 | 127.6 | 129.5 | 1.4 | 0 | 1065 MB |

The first 100-user run failed all 100 connections: the load script's own websocket keep-alive ping timed
out while the server was busy. `ws_load.py` now disables client pings (browsers do not send them); the
rerun above completed with 0 failures. Throughput is flat at ~1.8 renders/s from 25 users up: one CPU
core is the ceiling. No database, auth or REST API exists, so those phases do not apply.

## Capacity on Render free (estimate, not measured there)

Render free gives 0.1 CPU and 512 MB; this test machine had far more CPU. Memory says ~25 concurrent
visitors at most; CPU says each visitor waits several times longer than the local numbers. Treat
**about 5 concurrent visitors** as comfortable and 20-25 as the edge. Above that the instance runs out of
memory and restarts, dropping everyone. A paid instance is the only real fix; nothing in code changes it.
