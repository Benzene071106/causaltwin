"""Simulated machine with a KNOWN causal ground truth.

Why a simulator: on real plant data nobody knows the true causal graph, so you
cannot prove a discovery method is right. Here we write the graph ourselves,
generate data from it, and later score the discovered graph against it.

ALL DATA PRODUCED BY THIS MODULE IS SIMULATED. It is labelled as such in
`truth.json` and everywhere it is shown.

Design traps the causal engine must survive:
  * confounder  -> ambient_temp drives both motor_temp (a real cause path to the
                   KPI) and fan_current (a sensor with no effect on the KPI).
  * decoy       -> fan_current is strongly correlated with bearing_stress, and it
                   even moves BEFORE it, but changing it does nothing.
  * distractor  -> lube_pressure is pure noise, unrelated to everything.
  * regime shift-> at `regime_change_t` the coolant loses half its effect and a
                   new link spindle_speed -> motor_temp appears (dynamic graph).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = [
    "ambient_temp",    # exogenous, slow (weather / shop floor)   - observed confounder
    "load",            # operator setpoint                         - actionable
    "coolant_flow",    # operator setpoint                         - actionable
    "spindle_speed",   # operator setpoint                         - actionable
    "motor_temp",      # physical state
    "vibration",       # physical state
    "fan_current",     # sensor                                    - DECOY
    "lube_pressure",   # sensor                                    - unrelated noise
    "bearing_stress",  # KPI: drives failure probability
]
ACTIONABLE = ["load", "coolant_flow", "spindle_speed"]

# Display units: physical value = nominal + scale * model value. The model runs in
# standardised deviation units; these make "reduce spindle speed by 7%" readable.
UNITS = {
    "ambient_temp":   {"nominal": 30.0,   "scale": 2.0,   "unit": "degC"},
    "load":           {"nominal": 75.0,   "scale": 5.0,   "unit": "%"},
    "coolant_flow":   {"nominal": 40.0,   "scale": 4.0,   "unit": "L/min"},
    "spindle_speed":  {"nominal": 1500.0, "scale": 100.0, "unit": "rpm"},
    "motor_temp":     {"nominal": 65.0,   "scale": 3.0,   "unit": "degC"},
    "vibration":      {"nominal": 4.0,    "scale": 0.5,   "unit": "mm/s"},
    "fan_current":    {"nominal": 2.0,    "scale": 0.2,   "unit": "A"},
    "lube_pressure":  {"nominal": 3.0,    "scale": 0.2,   "unit": "bar"},
    "bearing_stress": {"nominal": 50.0,   "scale": 5.0,   "unit": "index"},
}
KPI = "bearing_stress"

# (source, target, lag) -> coefficient.  Self-lags are the AR terms.
EdgeMap = dict[tuple[str, str, int], float]

BASE_EDGES: EdgeMap = {
    # autoregressive memory
    ("ambient_temp", "ambient_temp", 1): 0.97,
    ("load", "load", 1): 0.80,
    ("coolant_flow", "coolant_flow", 1): 0.80,
    ("spindle_speed", "spindle_speed", 1): 0.80,
    ("motor_temp", "motor_temp", 1): 0.50,
    ("vibration", "vibration", 1): 0.30,
    ("fan_current", "fan_current", 1): 0.30,
    ("lube_pressure", "lube_pressure", 1): 0.50,
    ("bearing_stress", "bearing_stress", 1): 0.40,
    # physics
    ("load", "motor_temp", 1): 0.50,
    ("ambient_temp", "motor_temp", 1): 0.60,
    ("coolant_flow", "motor_temp", 1): -0.60,
    ("spindle_speed", "vibration", 1): 0.60,
    ("motor_temp", "vibration", 2): 0.30,
    ("vibration", "bearing_stress", 1): 0.50,
    ("motor_temp", "bearing_stress", 1): 0.40,
    # confounder -> decoy (fan spins up when the shop is hot)
    ("ambient_temp", "fan_current", 1): 0.80,
}


def regime2_edges() -> EdgeMap:
    """After the regime change: coolant degraded, spindle now heats the motor."""
    e = dict(BASE_EDGES)
    e[("coolant_flow", "motor_temp", 1)] = -0.30
    e[("spindle_speed", "motor_temp", 1)] = 0.40
    return e


@dataclass
class SimConfig:
    T: int = 3000
    regime_change_t: int = 2000
    seed: int = 7
    noise_sd: float = 1.0
    # failure model: P(fail_t) = sigmoid((bearing_stress_t - threshold) / scale)
    fail_threshold: float = 3.0
    fail_scale: float = 0.6
    regimes: list[EdgeMap] = field(default_factory=lambda: [BASE_EDGES, regime2_edges()])
    # Stress testing only: when True, the two causes of the KPI act through a saturating
    # curve, c * 2 * tanh(x / 2) (same slope at 0, flattens for large values), so the
    # plant is no longer linear like the twin assumes.
    nonlinear: bool = False


def _max_lag(edges: EdgeMap) -> int:
    return max(lag for (_, _, lag) in edges)


def simulate(cfg: SimConfig | None = None, shift: dict[str, float] | None = None,
             shift_from: int | None = None, schedule=None,
             exog: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Generate a linear lagged SCM time series with one regime change.

    `shift` = {variable: delta} applies a sustained intervention that moves the
    variable's mean level by `delta` (model units) while keeping its own noise,
    like changing a machine setpoint. Same seed -> same noise, so a shifted run
    is the exact counterfactual of the unshifted one. `shift_from` = t applies the
    shift only from time t on (an experiment started mid-run). `schedule` = array of
    0/1 per time step switches the shift on and off (a switchback experiment).
    """
    cfg = cfg or SimConfig()
    shift = shift or {}
    rng = np.random.default_rng(cfg.seed)
    n = len(VARIABLES)
    idx = {v: i for i, v in enumerate(VARIABLES)}
    burn = 200
    T = cfg.T + burn
    L = max(_max_lag(e) for e in cfg.regimes)
    X = np.zeros((T, n))
    noise = rng.normal(0.0, cfg.noise_sd, size=(T, n))
    noise[:, idx["ambient_temp"]] *= 0.5   # slow, large swings (weather / shift)
    noise[:, idx["fan_current"]] *= 0.5    # clean sensor: tracks ambient closely
    fail_u = rng.random(cfg.T)             # drawn up front so shifted runs share it
    for t in range(L, T):
        edges = cfg.regimes[0] if t - burn < cfg.regime_change_t else cfg.regimes[1]
        x = noise[t].copy()
        tt = t - burn
        if schedule is not None:
            active = 0 <= tt < len(schedule) and bool(schedule[tt])
        else:
            active = shift_from is None or tt >= shift_from
        for v, d in (shift.items() if active else ()):  # intercept that moves v's mean by d
            x[idx[v]] += d * (1.0 - edges.get((v, v, 1), 0.0))
        if exog:
            for v, arr in exog.items():
                if 0 <= tt < len(arr):
                    x[idx[v]] += arr[tt]
        for (src, tgt, lag), c in edges.items():
            xs = X[t - lag, idx[src]]
            if cfg.nonlinear and tgt == KPI and src != tgt:
                x[idx[tgt]] += c * 2.0 * np.tanh(xs / 2.0)
            else:
                x[idx[tgt]] += c * xs
        X[t] = x
    df = pd.DataFrame(X[burn:], columns=VARIABLES)
    df.index.name = "t"
    p = 1.0 / (1.0 + np.exp(-(df[KPI] - cfg.fail_threshold) / cfg.fail_scale))
    df["fail_prob"] = p
    df["failure"] = (fail_u < p).astype(int)
    return df


def truth_dict(cfg: SimConfig | None = None) -> dict:
    cfg = cfg or SimConfig()

    def edge_list(e: EdgeMap):
        return [
            {"source": s, "target": t, "lag": lag, "coef": c, "self_lag": s == t}
            for (s, t, lag), c in sorted(e.items())
        ]

    return {
        "data_label": "SIMULATED - generated by causaltwin/simulator.py, not real plant data",
        "variables": VARIABLES,
        "kpi": KPI,
        "units": UNITS,
        "actionable": ACTIONABLE,
        "exogenous": ["ambient_temp"] + ACTIONABLE,
        "confounder": "ambient_temp",
        "decoy": "fan_current",
        "distractor": "lube_pressure",
        "true_causes_of_kpi": ["vibration", "motor_temp"],
        "true_ancestors_of_kpi": ["vibration", "motor_temp", "spindle_speed", "load",
                                  "coolant_flow", "ambient_temp"],
        "regime_change_t": cfg.regime_change_t,
        "failure_model": {"type": "logistic", "threshold": cfg.fail_threshold,
                           "scale": cfg.fail_scale, "on": KPI},
        "seed": cfg.seed,
        "T": cfg.T,
        "regimes": [
            {"name": "regime_1_healthy_coolant", "t_start": 0, "t_end": cfg.regime_change_t,
             "edges": edge_list(cfg.regimes[0])},
            {"name": "regime_2_degraded_coolant", "t_start": cfg.regime_change_t, "t_end": cfg.T,
             "edges": edge_list(cfg.regimes[1])},
        ],
    }


def write(out_dir: str | Path = "data", cfg: SimConfig | None = None) -> tuple[Path, Path]:
    cfg = cfg or SimConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = simulate(cfg)
    csv_path = out / "sim_machine.csv"
    truth_path = out / "truth.json"
    df.to_csv(csv_path, float_format="%.5f")
    truth_path.write_text(json.dumps(truth_dict(cfg), indent=2))
    return csv_path, truth_path


# ---------------------------------------------------------------- different plants (3 Dec)
def _spectral_radius(edges: EdgeMap) -> float:
    """Stability of the lag system: spectral radius of its companion matrix."""
    n, idx = len(VARIABLES), {v: i for i, v in enumerate(VARIABLES)}
    L = _max_lag(edges)
    # same-step effects are absent (all lags >= 1), so the system is a plain VAR(L)
    A = np.zeros((L, n, n))
    for (s, t, lag), c in edges.items():
        A[lag - 1, idx[t], idx[s]] += c
    comp = np.zeros((n * L, n * L))
    comp[:n, :] = np.hstack(list(A))
    comp[n:, :-n] = np.eye(n * (L - 1))
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def random_plant(seed: int, n_calib: int = 2000) -> dict:
    """A different plant with the demo plant's causal STRUCTURE (decoy, confounder and
    noise sensor stay) and new coefficients. Protocol: docs/review-reruns-preregistration.md.
    Returns {"r1": EdgeMap, "r2": EdgeMap, "fail_threshold": float, "fail_scale": float}."""
    rng = np.random.default_rng([seed, 31337])
    while True:
        r1 = {}
        for (s, t, lag), c in BASE_EDGES.items():
            if s != t:
                r1[(s, t, lag)] = c * rng.uniform(0.5, 1.5)
            elif s == "ambient_temp":
                r1[(s, t, lag)] = c
            else:
                r1[(s, t, lag)] = min(c * rng.uniform(0.8, 1.2), 0.95)
        r2 = dict(r1)
        r2[("coolant_flow", "motor_temp", 1)] = 0.5 * r1[("coolant_flow", "motor_temp", 1)]
        r2[("spindle_speed", "motor_temp", 1)] = rng.uniform(0.2, 0.6)
        if _spectral_radius(r1) < 0.99 and _spectral_radius(r2) < 0.99:
            break
    # failure model from regime 1 (the healthy plant), used in both regimes, as in the demo
    k = simulate(SimConfig(seed=seed + 1_000_000, T=n_calib, regime_change_t=n_calib,
                           regimes=[r1, r1]))[KPI]
    return {"r1": r1, "r2": r2, "fail_threshold": float(k.mean() + 0.86 * k.std()),
            "fail_scale": float(0.175 * k.std())}
