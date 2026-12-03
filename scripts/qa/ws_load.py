"""Streamlit websocket load generator: N concurrent sessions, each opens the app socket and
reruns every page in turn, timing request -> script_finished (server render time).
Usage: python scripts/qa/ws_load.py ws://localhost:8501/_stcore/stream N [diagnosis,causes,...]
Run against a LOCAL server; on the free Render plan use N <= 3."""
import asyncio, json, os, statistics, sys, time
import websockets
from streamlit.proto import BackMsg_pb2, ForwardMsg_pb2
URL = sys.argv[1]; N = int(sys.argv[2])
PAGES = (sys.argv[3] if len(sys.argv) > 3 else "diagnosis,causes,simulate,evidence,data").split(",")
lat = {p: [] for p in PAGES}; fails = []; timeouts = 0

async def rerun(ws, page):
    m = BackMsg_pb2.BackMsg()
    m.rerun_script.query_string = ""
    m.rerun_script.page_name = "" if page == "diagnosis" else page
    t0 = time.perf_counter(); await ws.send(m.SerializeToString())
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=300)
        f = ForwardMsg_pb2.ForwardMsg(); f.ParseFromString(raw)
        t = f.WhichOneof("type")
        if t == "delta" and f.delta.WhichOneof("type") == "new_element" and f.delta.new_element.WhichOneof("type") == "exception":
            fails.append((page, f.delta.new_element.exception.message[:100]))
        if t == "script_finished":
            return time.perf_counter() - t0

async def user(i):
    global timeouts
    await asyncio.sleep(i * 0.05)
    try:
        async with websockets.connect(URL, subprotocols=["streamlit"], max_size=2**28, open_timeout=60, ping_interval=None) as ws:
            for p in PAGES:
                try:
                    lat[p].append(await rerun(ws, p))
                except asyncio.TimeoutError:
                    timeouts += 1; fails.append((p, "timeout")); return
    except Exception as e:
        fails.append(("connect", repr(e)[:100]))

async def main():
    t0 = time.perf_counter()
    await asyncio.gather(*(user(i) for i in range(N)))
    wall = time.perf_counter() - t0
    allv = sorted(v for l in lat.values() for v in l)
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")
    out = {"users": N, "wall_s": round(wall, 1), "requests": len(allv), "rps": round(len(allv) / wall, 2),
           "failed": len(fails), "timeouts": timeouts,
           "avg": round(statistics.mean(allv), 2) if allv else None, "p50": round(q(allv, .5), 2),
           "p90": round(q(allv, .9), 2), "p95": round(q(allv, .95), 2), "p99": round(q(allv, .99), 2),
           "per_page_p50": {p: round(q(sorted(v), .5), 2) for p, v in lat.items()},
           "fail_samples": fails[:3]}
    print(json.dumps(out), flush=True)
asyncio.run(main())
