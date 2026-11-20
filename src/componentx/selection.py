"""Per-vehicle sampling and fold-local feature selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import stratified_auc


def sample_per_vehicle(vehicle: np.ndarray, idx: np.ndarray, k: int, rng) -> np.ndarray:
    """Up to k random readouts per vehicle from the rows idx (sorted row indices)."""
    df = pd.DataFrame({"v": vehicle[idx], "r": rng.random(len(idx)), "i": idx})
    rank = df.groupby("v").r.rank(method="first")
    return np.sort(df.i[rank <= k].to_numpy())


def select_features(F: pd.DataFrame, y: np.ndarray, age: np.ndarray, n: int = 20, sample: int = 120_000,
                    min_strat: float = 0.02, rho_cut: float = 0.9, seed: int = 0) -> list[str]:
    """Fold-local feature selection on the given (training) rows.

    Mean rank of |AUC - 0.5| and age-stratified |AUC - 0.5|; features with stratified |AUC - 0.5| < min_strat
    are excluded, and one feature is kept per redundancy group (|Spearman rho| > rho_cut).
    """
    from sklearn.metrics import roc_auc_score
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), min(sample, len(y)), replace=False)
    strata = pd.qcut(age[idx], 10, labels=False, duplicates="drop")
    sep, sep_age = {}, {}
    for c in F.columns:
        x = F[c].to_numpy()[idx]
        ok = np.isfinite(x)
        sep[c] = abs(roc_auc_score(y[idx][ok], x[ok]) - 0.5)
        sep_age[c] = abs(stratified_auc(x[ok], y[idx][ok], strata[ok]) - 0.5)
    sep, sep_age = pd.Series(sep), pd.Series(sep_age)
    combined = pd.concat([sep.rank(ascending=False), sep_age.rank(ascending=False)], axis=1).mean(axis=1).sort_values()
    rho = F.iloc[idx[:50_000]].corr(method="spearman").abs().fillna(0).to_numpy()
    np.fill_diagonal(rho, 1)
    clusters = pd.Series(fcluster(linkage(squareform(1 - rho, checks=False), method="average"),
                                  t=1 - rho_cut, criterion="distance"), index=F.columns)
    keep = []
    for c in combined.index:
        if sep_age[c] < min_strat or any(clusters[c] == clusters[k_] for k_ in keep):
            continue
        keep.append(c)
        if len(keep) == n:
            break
    return keep
