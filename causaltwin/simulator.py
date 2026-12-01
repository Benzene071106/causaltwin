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


def _max_lag(edges: EdgeMap) -> int:
    return max(lag for (_, _, lag) in edges)


def simulate(cfg: SimConfig | None = None) -> pd.DataFrame:
    """Generate a linear lagged SCM time series with one regime change."""
    cfg = cfg or SimConfig()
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
    for t in range(L, T):
        edges = cfg.regimes[0] if t - burn < cfg.regime_change_t else cfg.regimes[1]
        x = noise[t].copy()
        for (src, tgt, lag), c in edges.items():
            x[idx[tgt]] += c * X[t - lag, idx[src]]
        X[t] = x
    df = pd.DataFrame(X[burn:], columns=VARIABLES)
    df.index.name = "t"
    p = 1.0 / (1.0 + np.exp(-(df[KPI] - cfg.fail_threshold) / cfg.fail_scale))
    df["fail_prob"] = p
    df["failure"] = (rng.random(len(df)) < p).astype(int)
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
        "actionable": ACTIONABLE,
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
