"""Live mode: the twin follows the machine step by step and updates itself.

A LiveMonitor holds a data stream (a recorded or simulated machine) and a position in
it. The twin is learned once from the first `train` steps. Each call to advance() lets
more data arrive, and the monitor:
  1. tracks the failure risk the current twin sees in the recent window,
  2. runs the plant-change alarm (drift.py) on every twin equation,
  3. after an alarm, waits until `refit` new steps exist, re-learns the causal graph and
     the twin from them, re-plans the smallest fix, and re-checks the old fix.
The state is plain Python, so a Streamlit session can keep it between reruns.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import drift, twin
from .discovery import run_pcmci


@dataclass
class Plan:
    t_learned: tuple[int, int]
    edges: list
    scm: twin.SCM
    fm: twin.FailureModel
    rec: list
    sentence: str


@dataclass
class LiveMonitor:
    df: pd.DataFrame                    # stream: variables (+ failure column)
    variables: list[str]
    kpi: str
    levers: list[str]
    units: dict
    exogenous: list[str]
    threshold: float
    train: int = 1500
    window: int = 200
    check_every: int = 25
    refit: int = 800
    t: int = 0
    plans: list[Plan] = field(default_factory=list)
    alarm: dict | None = None
    log: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.t = self.train
        self.plans = [self._learn(0, self.train)]
        self.log.append({"t": self.train, "kind": "learned",
                         "text": f"Twin learned from steps 0–{self.train}. {self.plans[0].sentence}"})

    # ------------------------------------------------------------------ internals
    def _learn(self, a: int, b: int) -> Plan:
        seg = self.df.iloc[a:b]
        res = run_pcmci(seg[self.variables], tau_max=3, alpha=0.01, exogenous=self.exogenous)
        edges = [(e["source"], e["target"], e["lag"]) for e in res["edges"]]
        scm = twin.fit_scm(seg[self.variables], edges)
        fm = twin.fit_failure(seg[self.kpi], seg["failure"])
        rec = twin.smallest_fix(scm, fm, seg[self.kpi], self.kpi, self.levers, self.units)
        return Plan((a, b), edges, scm, fm, rec, twin.sentence(rec, self.units))

    def fresh(self) -> "LiveMonitor":
        """An independent monitor at the starting point, without re-learning the first twin.
        The stream and the first plan are shared read-only; everything advance() changes
        (position, alarm, plans, log) is the copy's own. Assumes `self` has not advanced."""
        m = copy.copy(self)
        m.t, m.alarm = self.train, None
        m.plans, m.log = self.plans[:1], self.log[:1]
        return m

    @property
    def plan(self) -> Plan:
        return self.plans[-1]

    def stats(self) -> pd.DataFrame:
        """Alarm statistic per equation for every check so far (index = absolute step)."""
        first = self.plans[0]
        seg = self.df[self.variables].iloc[self.train:self.t].reset_index(drop=True)
        if len(seg) < self.window:
            return pd.DataFrame()
        st = drift.window_stat(drift.standardised_residuals(first.scm, seg), self.window,
                               self.check_every)
        st.index = st.index + self.train
        return st

    # ------------------------------------------------------------------ public
    @property
    def done(self) -> bool:
        return self.t >= len(self.df)

    def advance(self, n: int) -> list[dict]:
        """Let `n` more steps arrive. Returns the log entries this produced."""
        before = len(self.log)
        self.t = min(self.t + n, len(self.df))
        if self.alarm is None:
            st = self.stats()
            if len(st):
                a = drift.first_alarm(st, self.threshold)
                if a:
                    self.alarm = a
                    self.log.append({"t": a["t"], "kind": "alarm",
                                     "text": f"Plant change detected at t = {a['t']}: the "
                                             f"{a['equation'].replace('_', ' ')} equation stopped "
                                             f"fitting. Collecting {self.refit} new steps to re-learn."})
        if self.alarm is not None and len(self.plans) == 1:
            start = self.alarm["t"] + 1
            if self.t >= start + self.refit:
                old = self.plan
                new = self._learn(start, start + self.refit)
                self.plans.append(new)
                seg = self.df.iloc[start:start + self.refit]
                old_best = next((r for r in old.rec if r["fix"]), None)
                check = ""
                if old_best:
                    d = twin.to_model_delta(old_best["variable"], old_best["fix"]["pct"], self.units)
                    now = twin.what_if(new.scm, new.fm, seg[self.kpi], self.kpi,
                                       {old_best["variable"]: d})["rel_reduction"]
                    check = (f" The old fix ({old_best['variable'].replace('_', ' ')} "
                             f"{old_best['fix']['pct']:+.1f}%) is now predicted to cut failures by "
                             f"{100 * now:.0f}% (it promised {100 * old_best['fix']['rel_reduction']:.0f}%).")
                old_e = {(s, t) for s, t, _ in old.edges if s != t}
                new_e = {(s, t) for s, t, _ in new.edges if s != t}
                gained = sorted(new_e - old_e)
                lost = sorted(old_e - new_e)
                self.log.append({"t": self.t, "kind": "replanned",
                                 "text": f"Re-learned from steps {start}–{start + self.refit}. "
                                         f"{new.sentence}{check}",
                                 "links_gained": gained, "links_lost": lost})
        return self.log[before:]

    def risk(self, last: int = 200) -> float:
        """Mean failure probability the current twin assigns to the most recent window."""
        k = self.df[self.kpi].iloc[max(0, self.t - last):self.t].to_numpy()
        return float(self.plan.fm.prob(k).mean()) if len(k) else float("nan")

    def status(self) -> str:
        if self.alarm is None:
            return "monitoring"
        if len(self.plans) == 1:
            got = max(0, self.t - self.alarm["t"] - 1)
            return f"re-learning ({min(got, self.refit)}/{self.refit} steps)"
        return "re-planned"
