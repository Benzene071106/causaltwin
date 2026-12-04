"""Second real-hardware test: Causal Chambers light tunnel (a physical lab rig, not a plant).

Protocol: docs/causal-chambers-light-tunnel-preregistration.md (fixed before any run).
Reuses the wind-tunnel scoring in chambers.py. The same-step PCMCI+ variant here is NOT what the
app runs; it is a declared variant reported in its own row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MD5 = {"lt_walks_v1": "dcad019186661a56de7a2d1db97fc2f0",
       "lt_interventions_standard_v1": "476664d024f88e8b7640998bb5e9ee33"}

ACTUATORS = ["red", "green", "blue", "pol_1", "pol_2", "l_11", "l_12", "l_21", "l_22", "l_31", "l_32"]
SENSORS = ["current", "angle_1", "angle_2", "ir_1", "vis_1", "ir_2", "vis_2", "ir_3", "vis_3"]
VARIABLES = ACTUATORS + SENSORS

# Published ground truth, light tunnel standard configuration
# (causalchamber.ground_truth `_edges_lt_standard`), copied so the app does not need the package.
LT_STANDARD_EDGES = [
    ("red", "ir_1"), ("green", "ir_1"), ("blue", "ir_1"), ("red", "ir_2"), ("green", "ir_2"),
    ("blue", "ir_2"), ("red", "ir_3"), ("green", "ir_3"), ("blue", "ir_3"), ("red", "vis_1"),
    ("green", "vis_1"), ("blue", "vis_1"), ("red", "vis_2"), ("green", "vis_2"), ("blue", "vis_2"),
    ("red", "vis_3"), ("green", "vis_3"), ("blue", "vis_3"), ("red", "current"),
    ("green", "current"), ("blue", "current"), ("pol_1", "ir_3"), ("pol_2", "ir_3"),
    ("pol_1", "vis_3"), ("pol_2", "vis_3"), ("pol_1", "angle_1"), ("pol_2", "angle_2"),
    ("v_angle_1", "angle_1"), ("osr_angle_1", "angle_1"), ("v_angle_2", "angle_2"),
    ("osr_angle_2", "angle_2"), ("v_c", "current"), ("osr_c", "current"), ("l_11", "ir_1"),
    ("l_12", "ir_1"), ("l_11", "vis_1"), ("l_12", "vis_1"), ("t_ir_1", "ir_1"),
    ("diode_ir_1", "ir_1"), ("t_vis_1", "vis_1"), ("diode_vis_1", "vis_1"), ("l_21", "ir_2"),
    ("l_22", "ir_2"), ("l_21", "vis_2"), ("l_22", "vis_2"), ("t_ir_2", "ir_2"),
    ("diode_ir_2", "ir_2"), ("t_vis_2", "vis_2"), ("diode_vis_2", "vis_2"), ("l_31", "ir_3"),
    ("l_32", "ir_3"), ("l_31", "vis_3"), ("l_32", "vis_3"), ("t_ir_3", "ir_3"),
    ("diode_ir_3", "ir_3"), ("t_vis_3", "vis_3"), ("diode_vis_3", "vis_3"),
]

N_BLOCKS, BLOCK = 10, 2000


def truth_edges(variables: list[str] = VARIABLES) -> set[tuple[str, str]]:
    v = set(variables)
    return {(s, t) for s, t in LT_STANDARD_EDGES if s in v and t in v}


def knowledge_only(variables: list[str] = VARIABLES) -> set[tuple[str, str]]:
    return {(a, s) for a in ACTUATORS if a in variables for s in SENSORS if s in variables}


def blocks(df: pd.DataFrame, n: int = N_BLOCKS, size: int = BLOCK) -> list[pd.DataFrame]:
    if len(df) < n * size:
        raise ValueError(f"need {n * size} rows, got {len(df)}")
    return [df.iloc[i * size:(i + 1) * size].reset_index(drop=True) for i in range(n)]


def intervention_files(names: list[str]) -> list[tuple[str, str]]:
    """(file stem, actuator) for files that intervene on one of our 11 actuators."""
    out = []
    for f in names:
        if not f.startswith("uniform_") or f == "uniform_reference":
            continue
        target, _strength = f[len("uniform_"):].rsplit("_", 1)
        if target in ACTUATORS:
            out.append((f, target))
    return sorted(out)


def real_shift(ref: pd.DataFrame, exp: pd.DataFrame, actuator: str,
               sensors: list[str] = SENSORS) -> dict:
    """Effect of an intervention file vs the reference: mean difference per sensor (Welch)."""
    out = {}
    for s in sensors:
        diff = float(exp[s].mean() - ref[s].mean())
        p = float(stats.ttest_ind(exp[s], ref[s], equal_var=False).pvalue) \
            if exp[s].std() > 0 or ref[s].std() > 0 else (0.0 if diff else 1.0)
        out[s] = {"effect": diff, "p": p}
    return {"actuator": actuator, "delta": float(exp[actuator].mean() - ref[actuator].mean()),
            "sensors": out}


def same_step_corr_graph(df: pd.DataFrame, threshold: float = 0.3) -> set[tuple[str, str]]:
    """|r| >= threshold at lag 0; actuator -> sensor oriented, sensor pairs both ways."""
    cols = list(df.columns)
    r = np.corrcoef(df.to_numpy().T)
    out = set()
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i >= j or not abs(r[i, j]) >= threshold:
                continue
            if a in ACTUATORS and b in ACTUATORS:
                continue
            if a in ACTUATORS:
                out.add((a, b))
            elif b in ACTUATORS:
                out.add((b, a))
            else:
                out |= {(a, b), (b, a)}
    return out


def pcmciplus_assumptions(names: list[str], tau_max: int = 1) -> dict:
    """Actuators: no parents but their own past. Actuator -> sensor allowed at lag 0 (only that
    way round). Sensor - sensor at lag 0 left free. Any variable -> sensor at lag >= 1."""
    la = {}
    for j, t in enumerate(names):
        d = {}
        if t in ACTUATORS:
            d.update({(j, -tau): "-?>" for tau in range(1, tau_max + 1)})
            d.update({(i, 0): "<?-" for i, s in enumerate(names) if s not in ACTUATORS})
        else:
            d.update({(i, -tau): "-?>" for i in range(len(names)) for tau in range(1, tau_max + 1)})
            for i, s in enumerate(names):
                if i == j:
                    continue
                d[(i, 0)] = "-?>" if s in ACTUATORS else "o?o"
        la[j] = d
    return la


def run_pcmciplus(df: pd.DataFrame, tau_max: int = 1, pc_alpha: float = 0.01) -> dict:
    """Declared same-step variant (NOT in the app). Returns oriented lagged edges for the twin
    and the summary edges for graph scoring (unoriented links count both ways)."""
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    names = list(df.columns)
    p = PCMCI(dataframe=pp.DataFrame(df.to_numpy(), var_names=names), cond_ind_test=ParCorr(), verbosity=0)
    res = p.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=pc_alpha,
                          link_assumptions=pcmciplus_assumptions(names, tau_max))
    return graph_to_edges(res["graph"], names)


def graph_to_edges(graph: np.ndarray, names: list[str]) -> dict:
    oriented, summary_edges, unoriented = [], set(), 0
    n, _, L = graph.shape
    for i in range(n):
        for j in range(n):
            for tau in range(L):
                g = graph[i, j, tau]
                if g == "-->":
                    if i != j:
                        summary_edges.add((names[i], names[j]))
                    oriented.append((names[i], names[j], tau))
                elif tau == 0 and g in ("o-o", "x-x") and i < j:
                    summary_edges |= {(names[i], names[j]), (names[j], names[i])}
                    unoriented += 1
    return {"lagged": oriented, "summary": summary_edges, "n_unoriented": unoriented}
