"""Bayes decision rule under the challenge cost matrix."""
from __future__ import annotations

import numpy as np

from .constants import COST


def bayes_decision(P: np.ndarray, prior_ratio: np.ndarray | None = None) -> np.ndarray:
    """Class with minimal expected cost; optional prior correction p'(c|x) ∝ p(c|x)·π'_c/π_c."""
    if prior_ratio is not None:
        P = P * prior_ratio
        P = P / P.sum(axis=1, keepdims=True)
    return np.argmin(P @ COST, axis=1)
