"""Tennessee Eastman Process (TEP): root-cause diagnosis on a standard industrial benchmark.

Data: Braatz group's closed-loop TEP files (Russell, Chiang & Braatz 2000), mirrored at
github.com/camaramm/tennessee-eastman-profBraatz. TEP itself is a SIMULATOR of a real
chemical plant, written by Eastman Chemical (Downs & Vogel 1993). It is not our simulator,
but it is not real plant data either.

Each *_te.dat file: 960 samples x 52 variables, one sample every 3 minutes; the fault
starts at sample 160 (hour 8). d00.dat (normal operation) is stored transposed.

Root-cause ground truth (ROOT_SITES) was written down BEFORE any diagnosis was run,
from the disturbance table in Downs & Vogel: for each fault we list the measured and
manipulated variables that sit at the equipment where the disturbance enters. Faults
whose location has no measured variable (IDV 3, 9, 10, 13) or is undocumented
(IDV 16-20) are excluded up front.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

XMEAS = [
    "A feed (stream 1)", "D feed (stream 2)", "E feed (stream 3)", "A and C feed (stream 4)",
    "Recycle flow", "Reactor feed rate", "Reactor pressure", "Reactor level",
    "Reactor temperature", "Purge rate", "Separator temperature", "Separator level",
    "Separator pressure", "Separator underflow", "Stripper level", "Stripper pressure",
    "Stripper underflow", "Stripper temperature", "Stripper steam flow", "Compressor work",
    "Reactor cooling water outlet temp", "Condenser cooling water outlet temp",
    "Reactor feed A", "Reactor feed B", "Reactor feed C", "Reactor feed D", "Reactor feed E",
    "Reactor feed F", "Purge A", "Purge B", "Purge C", "Purge D", "Purge E", "Purge F",
    "Purge G", "Purge H", "Product D", "Product E", "Product F", "Product G", "Product H",
]
XMV = [
    "D feed valve", "E feed valve", "A feed valve", "A and C feed valve",
    "Compressor recycle valve", "Purge valve", "Separator liquid valve",
    "Stripper product valve", "Stripper steam valve", "Reactor cooling water valve",
    "Condenser cooling water valve",
]
CODES = [f"XMEAS{i}" for i in range(1, 42)] + [f"XMV{i}" for i in range(1, 12)]
LABELS = dict(zip(CODES, XMEAS + XMV))
FAULT_START = 160  # sample index in *_te.dat files
MINUTES_PER_SAMPLE = 3

_S1 = ["XMEAS1", "XMV3"]            # stream 1, A feed
_S4 = ["XMEAS4", "XMV4"]            # stream 4, A and C feed
_RCW = ["XMEAS21", "XMV10"]         # reactor cooling water
_CCW = ["XMEAS22", "XMV11"]         # condenser cooling water

ROOT_SITES = {
    1: {"name": "A/C feed ratio step (stream 4)", "sites": _S4},
    2: {"name": "B composition step (stream 4)", "sites": _S4},
    4: {"name": "Reactor cooling water inlet temperature step", "sites": _RCW},
    5: {"name": "Condenser cooling water inlet temperature step", "sites": _CCW},
    6: {"name": "A feed loss (stream 1)", "sites": _S1},
    7: {"name": "C header pressure loss (stream 4)", "sites": _S4},
    8: {"name": "A, B, C feed composition random variation (stream 4)", "sites": _S4},
    11: {"name": "Reactor cooling water inlet temperature random variation", "sites": _RCW},
    12: {"name": "Condenser cooling water inlet temperature random variation", "sites": _CCW},
    14: {"name": "Reactor cooling water valve sticking", "sites": _RCW},
    15: {"name": "Condenser cooling water valve sticking", "sites": _CCW},
    21: {"name": "Stream 4 valve fixed at steady-state position", "sites": _S4},
}

URL = "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master/{}"


def read(path: str | Path) -> pd.DataFrame:
    x = np.loadtxt(path)
    if x.shape[0] == 52 and x.shape[1] != 52:  # d00.dat is stored transposed
        x = x.T
    assert x.shape[1] == 52, x.shape
    return pd.DataFrame(x, columns=CODES)


def load_normal(folder: str | Path) -> pd.DataFrame:
    return read(Path(folder) / "d00.dat")


def load_fault(folder: str | Path, idv: int) -> pd.DataFrame:
    return read(Path(folder) / f"d{idv:02d}_te.dat")
