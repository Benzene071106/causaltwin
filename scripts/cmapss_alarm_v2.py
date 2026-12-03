"""C-MAPSS plant-change alarm, v2: can an honest fix close the 41 vs 46 gap?

Protocol: docs/cmapss-alarm-preregistration.md (committed before any run).
  * Learning = FD001 engines 1-50 (graph, equations, thresholds, false-alarm budget).
  * Validation = FD001 engines 51-100 (the v1 test set, now only for picking variants).
  * Sealed A = FD003 train (100 engines), Sealed B = FD001 test + RUL (100 engines).
Every statistic on the menu is offered to both monitors; both are calibrated to at most
2 of 50 learning engines alarming in their healthy part; both are picked on validation
by the same rule.

  python scripts/cmapss_alarm_v2.py select   -> results/cmapss_v2_selection.json
  python scripts/cmapss_alarm_v2.py sealed   -> results/cmapss_v2.json  (run once)
  python scripts/cmapss_alarm_v2.py links    -> results/cmapss_v2_links.json (learning engines only:
      re-learn the graph from each engine's own healthy variation, offsets removed)
"""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from causaltwin import cmapss  # noqa: E402
from causaltwin.tep import MechanismModel  # noqa: E402

W, K, Q, C, FA_MAX = 15, 3, 0.995, 30, 2
DATA = ROOT / "data" / "cmapss"
SEL = ROOT / "results" / "cmapss_v2_selection.json"
OUT = ROOT / "results" / "cmapss_v2.json"
MODELS = ("learned", "same_cycle")


class Lab:
    """Everything fitted on the learning engines; nothing here sees other engines."""

    def __init__(self):
        df = cmapss.load(DATA / "train_FD001.txt")
        self.learn = df[df.unit <= 50]
        self.val = df[df.unit > 50]
        h = cmapss.healthy(self.learn)
        self.hl = {u: len(g) for u, g in h.groupby("unit")}
        self.z = cmapss.standardiser(h)
        Hs = cmapss.stack(h, self.z)
        links = json.loads((ROOT / "results" / "cmapss_links.json").read_text())
        self.models = {"learned": MechanismModel(Hs, links),
                       "same_cycle": MechanismModel(Hs, [lk for lk in links if lk["lag"] == 0])}
        self.eqs = {k: [v for v in cmapss.SENSORS if any(t == v for _, t, _ in m.edges)]
                    for k, m in self.models.items()}
        self._sig = {}
        self.learn_sig = {u: self.signals(g) for u, g in self.learn.groupby("unit")}
        self.scale = {}
        for kind in ("raw",) + MODELS:
            X = pd.concat([s[kind].iloc[C:self.hl[u]] for u, s in self.learn_sig.items()])
            sd = X.std()
            self.scale[kind] = (sd, (X / sd).corr().to_numpy())

    def signals(self, g: pd.DataFrame) -> dict:
        g = g.reset_index(drop=True)
        zz = self.z(g)
        out = {"raw": zz[cmapss.SENSORS] - zz[cmapss.SENSORS].iloc[:C].mean()}
        for k, m in self.models.items():
            r = m.residual_z(zz)[self.eqs[k]]
            out[k] = r - r.iloc[:C].mean()            # commissioning: own offset
        return out

    def stat(self, sig: dict, kind: str, how: str) -> pd.DataFrame:
        sd, corr = self.scale[kind]
        return cmapss.make_stat(sig[kind] / sd, how, W, corr)

    def fit_monitor(self, parts: list[tuple[str, str]]) -> dict:
        """parts: [(signal kind, statistic)]; one part = single monitor, two = union."""
        thr = []
        for kind, how in parts:
            cal = pd.concat([self.stat(s, kind, how).iloc[C:self.hl[u]].dropna()
                             for u, s in self.learn_sig.items()])
            thr.append(cal.quantile(Q))
        cal_eng = [[(self.stat(s, kind, how).iloc[C:self.hl[u]], t) for (kind, how), t in zip(parts, thr)]
                   for u, s in self.learn_sig.items()]
        f = cmapss.calibrate_factor(cal_eng, K, FA_MAX)
        return {"parts": parts, "thr": [t * f for t in thr], "factor": f}

    def run(self, mon: dict, df: pd.DataFrame) -> list[dict]:
        rows = []
        for u, g in df.groupby("unit"):
            sig = self.signals(g)
            stats = []
            for (kind, how), t in zip(mon["parts"], mon["thr"]):
                s = self.stat(sig, kind, how)
                s.iloc[:C] = np.nan                     # no alarms during commissioning
                stats.append((s, t))
            i, name = cmapss.first_alarm_union(stats, K)
            o = cmapss.outcome(i, int(g["life"].iloc[0]))
            rows.append({"unit": int(u), "life": int(g["life"].iloc[0]), "cycles_seen": len(g),
                         "first_named": name, **o})
        return rows


def name(parts):
    return " + ".join(f"{k}:{h}" for k, h in parts)


def select(lab: Lab) -> dict:
    ours_menu = [[(m, h)] for m in MODELS for h in cmapss.STATS]
    base_menu = [[("raw", h)] for h in cmapss.STATS]
    table = {}

    def score(parts):
        mon = lab.fit_monitor(parts)
        s = cmapss.summarise(lab.run(mon, lab.val))
        table[name(parts)] = {**s, "factor": mon["factor"]}
        print(name(parts), s, mon["factor"], flush=True)
        return s

    best_eq = max(ours_menu, key=lambda p: cmapss.select_key(score(p)))
    best_raw = max(base_menu, key=lambda p: cmapss.select_key(score(p)))
    union = best_eq + best_raw
    score(union)
    ours = max([best_eq, union], key=lambda p: cmapss.select_key(table[name(p)]))
    return {"validation": "FD001 engines 51-100 (the v1 test set; used here only to choose)",
            "table": table, "best_equation_alarm": best_eq, "best_level_alarm": best_raw,
            "ours": ours, "baseline": best_raw,
            "v1_ours": [("learned", "msq")], "v1_baseline": [("raw", "msq")]}


def sealed(lab: Lab, sel: dict) -> dict:
    sets = {"A: FD003 train (100 engines, HPC + fan wear)": cmapss.load(DATA / "train_FD003.txt"),
            "B: FD001 test + RUL (100 engines, records stop before failure)":
                cmapss.load_truncated(DATA / "test_FD001.txt", DATA / "RUL_FD001.txt")}
    mons = {k: lab.fit_monitor([tuple(p) for p in sel[k]])
            for k in ("ours", "baseline", "v1_ours", "v1_baseline")}
    res = {}
    for sname, df in sets.items():
        runs = {k: lab.run(m, df) for k, m in mons.items()}
        both = [(a["lead"], b["lead"]) for a, b in zip(runs["ours"], runs["baseline"])
                if a["status"] == b["status"] == "caught"]
        res[sname] = {"summary": {k: cmapss.summarise(r) for k, r in runs.items()},
                      "paired_ours_vs_baseline": {
                          "both_caught": len(both),
                          "ours_earlier": sum(a > b for a, b in both),
                          "same_cycle": sum(a == b for a, b in both),
                          "baseline_earlier": sum(a < b for a, b in both)},
                      "engines": runs}
    return {"monitors": {k: {"parts": m["parts"], "factor": m["factor"]} for k, m in mons.items()},
            "sealed": res}


def main(phase: str):
    t0 = time.perf_counter()
    lab = Lab()
    if phase == "select":
        out = select(lab)
        SEL.write_text(json.dumps(out, indent=2, default=float))
    elif phase == "sealed":
        sel = json.loads(SEL.read_text())
        out = {"protocol": __doc__.strip(), "selection": {k: sel[k] for k in ("ours", "baseline")},
               "validation_table": sel["table"], **sealed(lab, sel)}
        out["runtime_s"] = round(time.perf_counter() - t0, 1)
        OUT.write_text(json.dumps(out, indent=2, default=float))
        for s, r in out["sealed"].items():
            print(s, json.dumps(r["summary"], indent=1), r["paired_ours_vs_baseline"])
    elif phase == "links":
        from causaltwin.tep import discover
        h = cmapss.healthy(lab.learn)
        within = pd.concat([cmapss.commissioned(lab.z(g), C) for _, g in h.groupby("unit")],
                           ignore_index=True)
        lk = discover(within, tau_max=1, alpha=0.01)
        orig = json.loads((ROOT / "results" / "cmapss_links.json").read_text())
        out = {"note": "PCMCI+ (ParCorr, tau_max 1, alpha 0.01) on the healthy cycles of engines 1-50, "
                       "each engine re-centred on its own first 30 cycles, so only cycle-to-cycle variation "
                       "inside an engine is left",
               "links_stacked_engines": len(orig),
               "links_stacked_engines_directed": sum(e["type"] == "-->" for e in orig if e["source"] != e["target"]),
               "links_within_engine": len(lk),
               "links_within_engine_directed": sum(e["type"] == "-->" for e in lk if e["source"] != e["target"]),
               "links": lk}
        (ROOT / "results" / "cmapss_v2_links.json").write_text(json.dumps(out, indent=2, default=str))
        print({k: v for k, v in out.items() if k != "links"})
    else:
        raise SystemExit("usage: cmapss_alarm_v2.py select|sealed|links")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
