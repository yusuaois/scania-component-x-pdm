"""Self-organising map, quantisation error, CUSUM and semi-supervised neuron risk."""
from __future__ import annotations

import numpy as np


def som_grid_size(n_samples: int) -> int:
    """Side length of a square map from M ≈ 5·sqrt(N)."""
    return int(round(np.sqrt(5 * np.sqrt(n_samples))))


def train_som(X: np.ndarray, side: int, n_iter: int, sigma: float, lr: float = 0.5, seed: int = 0,
              energy_every: int = 0, energy_sample: np.ndarray | None = None):
    """Online SOM training with MiniSom, initialised from the first two principal components.

    If energy_every > 0, the mean quantisation error on `energy_sample` is recorded during training.
    """
    from minisom import MiniSom
    som = MiniSom(side, side, X.shape[1], sigma=sigma, learning_rate=lr, random_seed=seed)
    som.pca_weights_init(X)
    order = np.random.default_rng(seed).integers(0, len(X), n_iter)
    energy = []
    for t in range(n_iter):
        x = X[order[t]]
        som.update(x, som.winner(x), t, n_iter)
        if energy_every and (t % energy_every == 0 or t == n_iter - 1):
            energy.append((t, quantization_error(energy_sample, som_weights(som))[0].mean()))
    return som, energy


def som_weights(som) -> np.ndarray:
    w = som.get_weights()
    return w.reshape(-1, w.shape[-1])


def quantization_error(X: np.ndarray, W: np.ndarray, chunk: int = 50_000):
    """Quantisation error (distance to the BMU) and BMU index for every row of X."""
    X = np.asarray(X, dtype=np.float64)
    w2 = (W ** 2).sum(axis=1)
    qe = np.empty(len(X)); bmu = np.empty(len(X), dtype=np.int32)
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        d2 = (x ** 2).sum(axis=1)[:, None] - 2 * x @ W.T + w2[None, :]
        b = d2.argmin(axis=1)
        bmu[s:s + chunk] = b
        qe[s:s + chunk] = np.sqrt(np.maximum(d2[np.arange(len(x)), b], 0))
    return qe, bmu
