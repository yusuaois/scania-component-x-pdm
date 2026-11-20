"""Class probabilities from survival curves and the k-nearest-neighbour Kaplan-Meier model."""
from __future__ import annotations

import numpy as np


HORIZONS = np.array([6.0, 12.0, 24.0, 48.0])  # class boundaries of the remaining useful life


def class_probs_from_survival(S: np.ndarray) -> np.ndarray:
    """S[:, j] = P(RUL > HORIZONS[j]) -> probabilities of classes 0..4."""
    S = np.minimum.accumulate(np.clip(S, 0, 1), axis=1)   # enforce monotonically decreasing
    return np.column_stack([S[:, 3], S[:, 2] - S[:, 3], S[:, 1] - S[:, 2], S[:, 0] - S[:, 1], 1 - S[:, 0]])


def knn_kaplan_meier(lib: np.ndarray, resid: np.ndarray, event: np.ndarray, query: np.ndarray,
                     k: int = 300, chunk: int = 4000) -> np.ndarray:
    """Similarity model: Kaplan-Meier estimate of the RUL from the k most similar library
    readouts. Returns S at HORIZONS (n_query x 4).
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k).fit(lib)
    out = np.empty((len(query), len(HORIZONS)))
    at_risk = k - np.arange(k)
    for s in range(0, len(query), chunk):
        _, ind = nn.kneighbors(query[s:s + chunk])
        r, e = resid[ind], event[ind]
        o = np.argsort(r, axis=1)
        r, e = np.take_along_axis(r, o, 1), np.take_along_axis(e, o, 1)
        logS = np.cumsum(e * np.log1p(-1.0 / at_risk), axis=1)
        for j, h in enumerate(HORIZONS):
            m = (r <= h).sum(axis=1)
            out[s:s + chunk, j] = np.where(m > 0, np.exp(logS[np.arange(len(r)), np.maximum(m - 1, 0)]), 1.0)
    return out
