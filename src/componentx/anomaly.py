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


def cusum_by_vehicle(score, vehicle, time, mu, sigma, k=0.5, own_reference=False):
    """One-sided CUSUM per vehicle: C_t = max(0, C_{t-1} + z_t - k).

    own_reference=False: z_t = (s_t - mu) / sigma   (reference: normal operation of the fleet)
    own_reference=True : z_t = (s_t - mean of earlier readouts of the same vehicle) / sigma
    Returns C_t in the original row order.
    """
    score = np.asarray(score, float); vehicle = np.asarray(vehicle); time = np.asarray(time, float)
    order = np.lexsort((time, vehicle))
    s, v = score[order], vehicle[order]
    out = np.empty(len(s)); c = 0.0; run_sum = 0.0; run_n = 0
    for i in range(len(s)):
        if i == 0 or v[i] != v[i - 1]:
            c, run_sum, run_n = 0.0, 0.0, 0
        if own_reference:
            ref = run_sum / run_n if run_n else s[i]
        else:
            ref = mu
        z = (s[i] - ref) / sigma
        c = max(0.0, c + z - k)
        out[i] = c
        run_sum += s[i]; run_n += 1
    res = np.empty(len(s)); res[order] = out
    return res


def neuron_risk(bmu_train: np.ndarray, y_train: np.ndarray, n_units: int, a: float = 20) -> np.ndarray:
    """Smoothed share of warning-window readouts per neuron."""
    cnt = np.bincount(bmu_train, minlength=n_units)
    pos = np.bincount(bmu_train, weights=y_train, minlength=n_units)
    return (pos + a * y_train.mean()) / (cnt + a)
