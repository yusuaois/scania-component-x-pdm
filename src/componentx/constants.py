"""Dataset constants: variable names, class windows and the cost matrix."""
from __future__ import annotations

import numpy as np


COUNTERS = ["171_0", "666_0", "427_0", "837_0", "309_0", "835_0", "370_0", "100_0"]

HISTS = {"167": 10, "272": 10, "291": 11, "158": 10, "459": 20, "397": 36}

CLASS_WINDOWS = [(6, 4), (12, 3), (24, 2), (48, 1)]  # (upper bound of ttend, class)

# cost matrix of the IDA 2024 Industrial Challenge: COST[actual, predicted]
COST = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0],
])


def hist_cols(h: str) -> list[str]:
    return [f"{h}_{i}" for i in range(HISTS[h])]


ALL_HIST_COLS = [c for h in HISTS for c in hist_cols(h)]

SENSOR_COLS = COUNTERS + ALL_HIST_COLS


def variable_of(col: str) -> str:
    return col.split("_")[0]
