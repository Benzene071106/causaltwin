"""Real-hardware test on Causal Chambers (Gamella, Peters & Buehlmann, Nature Machine
Intelligence 2025; https://causalchamber.org, data CC BY 4.0).

The wind tunnel is a small physical lab rig (two fans, a motorised hatch, barometers,
tachometers, current sensors, a microphone). It is NOT an industrial plant. Protocol:
docs/causal-chambers-preregistration.md (fixed before any run).

Pure functions here; the one-shot run is scripts/chambers_eval.py.
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BUCKET = "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables"
MD5 = {"wt_walks_v1": "19bb4e92cbe0b8dff49299b9b509ac36",
       "wt_validate_v1": "bde214eb50abc801307bf7d4aadcafc9"}

ACTUATORS = ["load_in", "load_out", "hatch", "pot_1", "pot_2"]
SENSORS = ["current_in", "current_out", "rpm_in", "rpm_out", "pressure_upwind",
           "pressure_downwind", "pressure_ambient", "pressure_intake", "mic",
           "signal_1", "signal_2"]
VARIABLES = ACTUATORS + SENSORS

# Published ground truth for the wind tunnel, standard configuration
# (causalchamber.ground_truth, `_edges_wt_standard`), copied so the app does not depend on
# the package. Edges whose source is a sensor *setting* (osr_*, v_*, res_*) are kept here
# for completeness; they drop out because those settings are constant in the walks.
WT_STANDARD_EDGES = [
    ("load_in", "rpm_in"), ("res_in", "rpm_in"), ("load_in", "rpm_out"),
    ("load_in", "current_in"), ("load_in", "current_out"), ("load_out", "rpm_in"),
    ("load_out", "rpm_out"), ("res_out", "rpm_out"), ("load_out", "current_out"),
    ("load_out", "current_in"), ("hatch", "rpm_in"), ("hatch", "rpm_out"),
    ("load_in", "pressure_intake"), ("hatch", "pressure_intake"),
    ("load_out", "pressure_intake"), ("osr_intake", "pressure_intake"),
    ("load_in", "pressure_upwind"), ("hatch", "pressure_upwind"),
    ("load_out", "pressure_upwind"), ("osr_upwind", "pressure_upwind"),
    ("load_in", "pressure_downwind"), ("hatch", "pressure_downwind"),
    ("load_out", "pressure_downwind"), ("osr_downwind", "pressure_downwind"),
    ("osr_ambient", "pressure_ambient"), ("osr_in", "current_in"), ("v_in", "current_in"),
    ("osr_out", "current_out"), ("v_out", "current_out"), ("pot_1", "signal_1"),
    ("osr_1", "signal_1"), ("v_1", "signal_1"), ("pot_1", "signal_2"), ("pot_2", "signal_2"),
    ("osr_2", "signal_2"), ("v_2", "signal_2"), ("pot_1", "mic"), ("load_in", "mic"),
    ("load_out", "mic"), ("hatch", "mic"), ("osr_mic", "mic"), ("v_mic", "mic"),
]

MAIN_EXPERIMENTS = {  # actuator -> validate files used for the best-lever question (I3)
    "load_in": ["validate_load_in"], "load_out": ["validate_load_out"],
    "hatch": ["validate_hatch_pressures", "validate_hatch_rpms"],
    "pot_1": ["validate_pot_1"], "pot_2": ["validate_pot_2"],
}


# ---------------------------------------------------------------- data
def fetch(name: str, root: Path) -> Path:
    """Download and unzip one dataset into root/name (md5-checked); cached."""
    out = root / name
    if out.exists() and any(out.rglob("*.csv")):
        return out
    raw = urllib.request.urlopen(f"{BUCKET}/{name}.zip", timeout=120).read()
    if hashlib.md5(raw).hexdigest() != MD5[name]:
        raise ValueError(f"{name}: checksum mismatch")
    out.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(raw)).extractall(out)
    return out


def csv_path(root: Path, name: str, file: str) -> Path:
    hits = list((root / name).rglob(f"{file}.csv"))
    if not hits:
        raise FileNotFoundError(f"{file}.csv not found under {root / name}")
    return hits[0]


def varying(df: pd.DataFrame, cols: list[str] = VARIABLES) -> list[str]:
    return [c for c in cols if c in df and df[c].std() > 1e-9]


def truth_edges(variables: list[str]) -> set[tuple[str, str]]:
    v = set(variables)
    return {(s, t) for s, t in WT_STANDARD_EDGES if s in v and t in v}


# ---------------------------------------------------------------- graph scoring
def summary(edges) -> set[tuple[str, str]]:
    """Collapse lagged (source, target, lag) or dict edges to directed summary edges."""
    out = set()
    for e in edges:
        s, t = (e["source"], e["target"]) if isinstance(e, dict) else (e[0], e[1])
        if s != t:
            out.add((s, t))
    return out


def score_graph(found: set, truth: set) -> dict:
    tp = len(found & truth)
    p = tp / len(found) if found else 0.0
    r = tp / len(truth) if truth else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "shd": len(found ^ truth),
            "n_found": len(found), "n_true": len(truth)}


def knowledge_only(variables: list[str]) -> set[tuple[str, str]]:
    acts = [a for a in ACTUATORS if a in variables]
    return {(a, s) for a in acts for s in variables if s not in ACTUATORS}


# ---------------------------------------------------------------- real interventions
def real_effects(df: pd.DataFrame, actuator: str, sensors: list[str] = SENSORS) -> dict:
    """Effect of switching `actuator` low -> high in a randomised experiment."""
    lo, hi = sorted(df[actuator].unique())[0], sorted(df[actuator].unique())[-1]
    a, b = df[df[actuator] == lo], df[df[actuator] == hi]
    out = {}
    for s in sensors:
        diff = float(b[s].mean() - a[s].mean())
        if b[s].std() == 0 and a[s].std() == 0:
            p = 0.0 if diff != 0 else 1.0
        else:
            p = float(stats.ttest_ind(b[s], a[s], equal_var=False).pvalue)
        out[s] = {"effect": diff, "p": p}
    return {"actuator": actuator, "low": float(lo), "high": float(hi), "sensors": out}


def classify(p: float, n_pairs: int) -> str:
    if p < 0.01 / n_pairs:
        return "effect"
    if p > 0.05:
        return "null"
    return "ambiguous"


# ---------------------------------------------------------------- effect predictors
def corr_slope(df: pd.DataFrame, actuator: str, sensor: str) -> tuple[float, bool]:
    """Per-unit slope of sensor on actuator (same time step); claims effect at |r| >= 0.3."""
    x, y = df[actuator].to_numpy(), df[sensor].to_numpy()
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0, False
    r = np.corrcoef(x, y)[0, 1]
    return float(np.polyfit(x, y, 1)[0]), bool(abs(r) >= 0.3)


def all_sensor_coef(df: pd.DataFrame, actuator: str, sensor: str) -> tuple[float, bool]:
    """Coefficient of the actuator in an OLS of the sensor on every other variable."""
    others = [c for c in df.columns if c != sensor]
    if actuator not in others:
        return 0.0, False
    fit = sm.OLS(df[sensor].to_numpy(), sm.add_constant(df[others].to_numpy())).fit()
    k = others.index(actuator) + 1
    return float(fit.params[k]), bool(fit.pvalues[k] < 0.01)


# ---------------------------------------------------------------- effect metrics
def effect_metrics(pairs: list[dict]) -> dict:
    """pairs: dicts with real, real_class, pred, claims. Returns I1, I2, I4."""
    eff = [q for q in pairs if q["real_class"] == "effect"]
    nul = [q for q in pairs if q["real_class"] == "null"]
    right = [q for q in eff if q["claims"] and np.sign(q["pred"]) == np.sign(q["real"])
             and q["pred"] != 0]
    i1 = len(right) / len(eff) if eff else float("nan")
    i2 = sum(not q["claims"] for q in nul) / len(nul) if nul else float("nan")
    logs = [abs(np.log10(q["pred"] / q["real"])) for q in right]
    return {"I1_sign": i1, "I2_null": i2,
            "I4_median_abs_log10": float(np.median(logs)) if logs else float("nan"),
            "I4_within_2x": float(np.mean([v <= np.log10(2) for v in logs])) if logs else float("nan"),
            "n_effect": len(eff), "n_null": len(nul), "n_right_sign": len(right)}


def best_lever(real: dict, pred: dict, sensors: list[str] = SENSORS) -> dict:
    """real/pred: {actuator: {sensor: value}} over the main experiments; real_sig the same
    shape with booleans under key '_sig'. Top-1 match per sensor with >= 1 real effect."""
    sig = real["_sig"]
    hits, n, detail = 0, 0, {}
    for s in sensors:
        acts = [a for a in real if a != "_sig" and s in real[a]]
        if not any(sig[a][s] for a in acts):
            continue
        true_best = max(acts, key=lambda a: abs(real[a][s]))
        pr = {a: abs(pred.get(a, {}).get(s, 0.0)) for a in acts}
        guess = max(acts, key=lambda a: pr[a]) if max(pr.values()) > 0 else None
        n += 1
        hits += guess == true_best
        detail[s] = {"real_best": true_best, "predicted_best": guess}
    return {"I3_best_lever": hits / n if n else float("nan"), "n_sensors": n, "detail": detail}
