"""Readout-level class labels for the training set and the challenge cost."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import CLASS_WINDOWS, COST


def readout_labels(ro: pd.DataFrame, tte: pd.DataFrame) -> pd.DataFrame:
    """Class label for every training readout.

    ttend is the time from the readout to the end of observation (repair or last readout).
    Repaired vehicles: class by time window before the repair (0..4).
    Censored vehicles: ttend > 48 -> class 0; ttend <= 48 -> -1 (unknown), because a repair shortly
    after the end of the study cannot be ruled out.
    """
    df = ro[["vehicle_id", "time_step"]].merge(tte, on="vehicle_id", how="left")
    ttend = df["length_of_study_time_step"] - df["time_step"]
    lab = np.zeros(len(df), dtype=np.int8)
    for upper, cls in reversed(CLASS_WINDOWS):
        lab[(ttend <= upper).to_numpy()] = cls
    rep = df["in_study_repair"].to_numpy() == 1
    lab = np.where(rep, lab, np.where(ttend > 48, 0, -1)).astype(np.int8)
    return pd.DataFrame({"vehicle_id": df["vehicle_id"].to_numpy(),
                         "time_step": df["time_step"].to_numpy(),
                         "ttend": ttend.to_numpy(np.float32),
                         "repaired": df["in_study_repair"].to_numpy(np.int8),
                         "label": lab})


def total_cost(y_true, y_pred) -> int:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    return int(COST[y_true, y_pred].sum())
