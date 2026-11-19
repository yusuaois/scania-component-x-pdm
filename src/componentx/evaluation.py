"""Confidence intervals and age-stratified discrimination."""
from __future__ import annotations

import numpy as np


def wilson_ci(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def stratified_auc(score, y, strata) -> float:
    """AUC within strata, weighted by the number of positive-negative pairs."""
    from sklearn.metrics import roc_auc_score
    score, y, strata = np.asarray(score), np.asarray(y), np.asarray(strata)
    num = den = 0.0
    for s in np.unique(strata):
        m = (strata == s) & np.isfinite(score)
        npos = int(y[m].sum()); nneg = int(m.sum()) - npos
        if npos and nneg:
            num += npos * nneg * roc_auc_score(y[m], score[m]); den += npos * nneg
    return num / den
