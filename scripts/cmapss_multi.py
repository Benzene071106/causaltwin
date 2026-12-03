"""C-MAPSS round 3: six operating conditions (FD002 learning/validation, FD004 + FD002
test sealed). Protocol: docs/cmapss-multicondition-preregistration.md (committed first).

Monitors (same statistic menu for all):
  ours        structural equations: the operating condition is a cause of every sensor
              (per-condition normalisation = its main effect), sensor-to-sensor links from
              PCMCI+ on each engine's own healthy variation; coefficients either shared or
              fitted per condition. Optionally OR'ed with the per-condition level monitor.
  strong      level monitor normalised per operating condition (headline comparison)
  naive       level monitor with one global normalisation (reported, never the headline)

  python scripts/cmapss_multi.py select   -> results/cmapss_multi_selection.json
  python scripts/cmapss_multi.py sealed   -> results/cmapss_multi.json  (run once)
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
from causaltwin.tep import MechanismModel, discover  # noqa: E402

W, K, Q, C = 15, 3, 0.995, 30
N_LEARN, FA_MAX = 130, 5            # <= 4% of learning engines
DATA = ROOT / "data" / "cmapss"
SEL = ROOT / "results" / "cmapss_multi_selection.json"
OUT = ROOT / "results" / "cmapss_multi.json"
LINKS = ROOT / "results" / "cmapss_multi_links.json"
EQ_KINDS = ("eq_shared", "eq_per_condition")


class Lab:
    def __init__(self):
        df = cmapss.load(DATA / "train_FD002.txt")
        self.learn, self.val = df[df.unit <= N_LEARN], df[df.unit > N_LEARN]
        h = cmapss.healthy(self.learn)
        self.hl = {u: len(g) for u, g in h.groupby("unit")}
        self.cn = cmapss.ConditionNormaliser(h)
        self.S = self.cn.sensors
        self.gn = cmapss.global_normaliser(h, self.S)
        within = pd.concat([cmapss.commissioned(self.cn(g).reset_index(drop=True), C)
                            for _, g in h.groupby("unit")], ignore_index=True)
        if LINKS.exists():
            links = json.loads(LINKS.read_text())
        else:
            links = discover(within, tau_max=1, alpha=0.01)
            LINKS.write_text(json.dumps(links, default=str))
        self.links = links
        self.shared = MechanismModel(within, links)
        hc = h.reset_index(drop=True)
        cond_h = cmapss.condition(hc)
        within_c = cond_h.to_numpy()   # condition of each stacked row (same order as `within`)
        self.per = {c: MechanismModel(within[within_c == c].reset_index(drop=True), links)
                    for c in sorted(set(within_c))}
        self.eqs = [v for v in self.S if any(t == v for _, t, _ in self.shared.edges)]
        self.learn_sig = {u: self.signals(g) for u, g in self.learn.groupby("unit")}
        self.scale = {}
        for kind in self.learn_sig[next(iter(self.learn_sig))]:
            X = pd.concat([s[kind].iloc[C:self.hl[u]] for u, s in self.learn_sig.items()])
            sd = X.std().replace(0, 1.0)
            self.scale[kind] = (sd, (X / sd).corr().fillna(0).to_numpy())

    def signals(self, g: pd.DataFrame) -> dict:
        g = g.reset_index(drop=True)
        zc = self.cn(g)
        out = {"strong": cmapss.commissioned(zc, C),
               "naive": cmapss.commissioned(self.gn(g), C)}
        if self.eqs:
            r = self.shared.residual_z(zc)[self.eqs]
            out["eq_shared"] = cmapss.commissioned(r, C)
            cond = cmapss.condition(g).to_numpy()
            rp = pd.DataFrame(np.nan, index=zc.index, columns=self.eqs)
            for c, m in self.per.items():
                rr = m.residual_z(zc)[self.eqs]
                rp[cond == c] = rr[cond == c]
            out["eq_per_condition"] = cmapss.commissioned(rp, C)
        return out

    def stat(self, sig, kind, how):
        sd, corr = self.scale[kind]
        return cmapss.make_stat(sig[kind] / sd, how, W, corr)

    def fit_monitor(self, parts):
        thr = [pd.concat([self.stat(s, k, h).iloc[C:self.hl[u]].dropna() for u, s in self.learn_sig.items()]
                         ).quantile(Q) for k, h in parts]
        cal = [[(self.stat(s, k, h).iloc[C:self.hl[u]], t) for (k, h), t in zip(parts, thr)]
               for u, s in self.learn_sig.items()]
        f = cmapss.calibrate_factor(cal, K, FA_MAX)
        return {"parts": parts, "thr": [t * f for t in thr], "factor": f}

    def run(self, mon, df):
        rows = []
        for u, g in df.groupby("unit"):
            sig = self.signals(g)
            stats = []
            for (k, h), t in zip(mon["parts"], mon["thr"]):
                s = self.stat(sig, k, h)
                s.iloc[:C] = np.nan
                stats.append((s, t))
            i, name = cmapss.first_alarm_union(stats, K)
            life = int(g["life"].iloc[0])
            rows.append({"unit": int(u), "life": life, "cycles_seen": len(g), "first_named": name,
                         **cmapss.outcome(i, life)})
        return rows


def name(parts):
    return " + ".join(f"{k}:{h}" for k, h in parts)


def select(lab):
    table = {}

    def score(parts):
        mon = lab.fit_monitor(parts)
        s = cmapss.summarise(lab.run(mon, lab.val))
        table[name(parts)] = {**s, "factor": mon["factor"]}
        print(name(parts), s, mon["factor"], flush=True)
        return s

    pick = lambda menu: max(menu, key=lambda p: cmapss.select_key(score(p)))  # noqa: E731
    best_eq = pick([[(k, h)] for k in EQ_KINDS for h in cmapss.STATS])
    strong = pick([[("strong", h)] for h in cmapss.STATS])
    naive = pick([[("naive", h)] for h in cmapss.STATS])
    hybrid = best_eq + strong
    score(hybrid)
    ours = max([best_eq, hybrid], key=lambda p: cmapss.select_key(table[name(p)]))
    return {"validation": f"FD002 train engines {N_LEARN + 1}-260", "table": table,
            "best_equation_alarm": best_eq, "ours": ours, "strong": strong, "naive": naive,
            "n_links": len(lab.links), "equations": lab.eqs, "sensors": lab.S}


def sealed(lab, sel):
    sets = {"C: FD004 train (249 engines, 6 conditions, HPC + fan wear)": cmapss.load(DATA / "train_FD004.txt"),
            "D: FD002 test + RUL (259 engines, records stop before failure)":
                cmapss.load_truncated(DATA / "test_FD002.txt", DATA / "RUL_FD002.txt")}
    mons = {k: lab.fit_monitor([tuple(p) for p in sel[k]]) for k in ("ours", "strong", "naive")}
    res = {}
    for sname, df in sets.items():
        runs = {k: lab.run(m, df) for k, m in mons.items()}
        both = [(a["lead"], b["lead"]) for a, b in zip(runs["ours"], runs["strong"])
                if a["status"] == b["status"] == "caught"]
        res[sname] = {"summary": {k: cmapss.summarise(r) for k, r in runs.items()},
                      "paired_ours_vs_strong": {"both_caught": len(both),
                                                "ours_earlier": sum(a > b for a, b in both),
                                                "same_cycle": sum(a == b for a, b in both),
                                                "strong_earlier": sum(a < b for a, b in both)},
                      "engines": runs}
    win = all(r["summary"]["ours"]["caught"] > r["summary"]["strong"]["caught"] for r in res.values())
    return {"monitors": {k: {"parts": m["parts"], "factor": m["factor"]} for k, m in mons.items()},
            "verdict_vs_strong": "win" if win else "no win", "sealed": res}


def main(phase):
    t0 = time.perf_counter()
    lab = Lab()
    if phase == "select":
        SEL.write_text(json.dumps(select(lab), indent=2, default=float))
    elif phase == "sealed":
        sel = json.loads(SEL.read_text())
        out = {"protocol": __doc__.strip(), "selection": {k: sel[k] for k in ("ours", "strong", "naive")},
               "validation_table": sel["table"], **sealed(lab, sel)}
        out["runtime_s"] = round(time.perf_counter() - t0, 1)
        OUT.write_text(json.dumps(out, indent=2, default=float))
        print(out["verdict_vs_strong"])
        for s, r in out["sealed"].items():
            print(s, json.dumps(r["summary"]), r["paired_ours_vs_strong"])
    else:
        raise SystemExit("usage: cmapss_multi.py select|sealed")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
