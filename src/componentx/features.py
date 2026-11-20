"""Causal imputation, usage-rate and operating-profile features, skewness-based transformation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin

from .constants import COUNTERS, HISTS, hist_cols
from .data import free_memory


def fill_cumulative(ro: pd.DataFrame, cols: list[str], method: str = "extrapolate") -> pd.DataFrame:
    """Fill missing values of cumulative variables per vehicle; returns only the columns `cols`.

      'locf'        : last observed value                         (causal)
      'extrapolate' : last value + last slope * dt                (causal; slope >= 0 by monotonicity)
      'nocb'        : next observed value                         (not causal, analysis only)
      'interp'      : linear interpolation in time                (not causal, analysis only)
    Only vehicles with at least one missing value in `cols` are processed.
    """
    res = ro[cols].copy()
    has_na = res.isna().any(axis=1)
    if not has_na.any():
        return res
    veh = ro.loc[has_na, "vehicle_id"].unique()
    m = ro["vehicle_id"].isin(veh).to_numpy()
    sub = ro.loc[m, ["vehicle_id", "time_step"] + cols]
    g = sub["vehicle_id"].to_numpy()
    t = sub["time_step"].to_numpy(np.float64)
    X = sub[cols].astype("float64")
    valid = X.notna()
    T = pd.DataFrame(np.where(valid, t[:, None], np.nan), index=X.index, columns=cols)
    lv = X.groupby(g).ffill()
    if method == "locf":
        est = lv
    elif method == "nocb":
        est = X.groupby(g).bfill()
    elif method == "interp":
        lt = T.groupby(g).ffill()
        nv, nt = X.groupby(g).bfill(), T.groupby(g).bfill()
        w = (t[:, None] - lt) / (nt - lt)
        est = lv + w * (nv - lv)
        est = est.fillna(lv).fillna(nv)
    elif method == "extrapolate":
        lt = T.groupby(g).ffill()
        pv, pt = lv.groupby(g).shift(), lt.groupby(g).shift()
        slope_valid = ((X - pv) / (T - pt)).where(valid)
        slope = slope_valid.groupby(g).ffill().fillna(0.0).clip(lower=0)
        est = lv + slope * (t[:, None] - lt)
    else:
        raise ValueError(method)
    res.loc[m, cols] = X.fillna(est).astype("float32").to_numpy()
    return res


MIN_DT = 2.0  # minimum time span for rates (shorter spans are numerically unstable)


def _expand_ffill(values: pd.DataFrame, obs: np.ndarray, ro: pd.DataFrame) -> pd.DataFrame:
    """Spread features computed on observed readouts to all readouts and carry the last value
    forward where values are missing (causal)."""
    full = pd.DataFrame(np.nan, index=ro.index, columns=values.columns, dtype="float32")
    full.loc[obs] = values.to_numpy(np.float32)
    return full.groupby(ro["vehicle_id"].to_numpy()).ffill()


def _lag_obs(sub: pd.DataFrame, cols, k: int):
    """Value k observed readouts earlier; the first readout at the start of a history."""
    g = sub.groupby("vehicle_id", sort=False)
    prev = g[cols].shift(k).fillna(g[cols].transform("first"))
    tprev = g["time_step"].shift(k).fillna(g["time_step"].transform("first"))
    return prev, tprev


def rate_features(ro: pd.DataFrame, k: int = 5, min_dt: float = MIN_DT) -> pd.DataFrame:
    """Usage rates from cumulative counters (removes the age confounder).

      rate_k_<c>   : (x_t - x_{t-k}) / (t - t_{t-k})   current intensity
      rate_life_<c>: x_t / t                            lifetime mean
      ratio_<c>    : rate_k / rate_life                 change in intensity
    Computed from observed counter values only; if the current value is missing, the last rate is carried
    forward (equivalent to linear extrapolation of the counter). Rates over spans < min_dt are set to NaN.
    """
    out = []
    for c in COUNTERS:
        obs = ro[c].notna().to_numpy()
        sub = ro.loc[obs, ["vehicle_id", "time_step", c]]
        prev, tprev = _lag_obs(sub, [c], k)
        dt = sub["time_step"] - tprev
        t = sub["time_step"]
        rk = ((sub[c] - prev[c]) / dt).where(dt >= min_dt)
        rl = (sub[c] / t).where(t >= min_dt)
        vals = pd.DataFrame({f"rate_k_{c}": rk, f"rate_life_{c}": rl,
                             f"ratio_{c}": rk / rl.where(rl > 0)})
        out.append(_expand_ffill(vals, obs, ro))
    return pd.concat(out, axis=1)


def _normalize_rows(a: np.ndarray) -> np.ndarray:
    s = a.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(s > 0, a / s, np.nan)
    return p


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (base 2, range [0, 1])."""
    q = np.broadcast_to(q, p.shape)
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.where(p > 0, p * np.log2(p / m), 0.0).sum(axis=1)
        kl_qm = np.where(q > 0, q * np.log2(q / m), 0.0).sum(axis=1)
    js = 0.5 * kl_pm + 0.5 * kl_qm
    js[np.isnan(p).any(axis=1) | np.isnan(q).any(axis=1)] = np.nan
    return js


def fleet_reference_profiles(ro: pd.DataFrame) -> dict[str, np.ndarray]:
    """Mean lifetime profile per histogram (label-free; compute on training data only)."""
    ref = {}
    for h in HISTS:
        cols = hist_cols(h)
        last = ro.loc[ro[cols[0]].notna()].groupby("vehicle_id", sort=False)[cols].last()
        p = _normalize_rows(last.to_numpy(np.float64))
        ref[h] = np.nanmean(p, axis=0)
    return ref


def profile_features(ro: pd.DataFrame, ref: dict[str, np.ndarray], k: int = 5,
                     n_early: int = 5) -> pd.DataFrame:
    """Operating-profile features from the histograms.

      js_fleet_<h> : JS divergence of the current increment profile (last k readouts) to the fleet profile
      js_self_<h>  : JS divergence to the vehicle's early profile (cumulative profile at readout n_early)
      centroid_<h> : centroid (mean relative bin index) of the increment profile
      entropy_<h>  : normalised Shannon entropy of the increment profile
    Computed from observed readouts only and carried forward where values are missing; all features are causal.
    """
    out = []
    for h, nb in HISTS.items():
        cols = hist_cols(h)
        obs = ro[cols[0]].notna().to_numpy()   # values are missing block-wise
        sub = ro.loc[obs, ["vehicle_id", "time_step"] + cols]
        cur = sub[cols].to_numpy(np.float32)
        prev, _ = _lag_obs(sub, cols, k)
        p = _normalize_rows(np.clip(cur - prev.to_numpy(np.float32), 0, None))
        pos = sub.groupby("vehicle_id", sort=False).cumcount().to_numpy()
        early = pd.DataFrame(np.where((pos == n_early - 1)[:, None], cur, np.nan)
                             ).groupby(sub["vehicle_id"].to_numpy()).ffill().to_numpy()
        pe = _normalize_rows(early)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1) / np.log(nb)
        ent[np.isnan(p).any(axis=1)] = np.nan
        vals = pd.DataFrame({f"js_fleet_{h}": js_divergence(p, ref[h][None, :]),
                             f"js_self_{h}": js_divergence(p, pe),
                             f"centroid_{h}": (p * np.arange(nb)).sum(axis=1) / (nb - 1),
                             f"entropy_{h}": ent}, index=sub.index)
        out.append(_expand_ffill(vals, obs, ro))
        del cur, prev, p, early, pe
    return pd.concat(out, axis=1)


def build_features(ro: pd.DataFrame, ref: dict[str, np.ndarray], k: int = 5, n_early: int = 5,
                   n_chunks: int = 4, min_dt: float = MIN_DT) -> pd.DataFrame:
    """Rate and profile features, computed in vehicle chunks (same result, less memory)."""
    vids = ro["vehicle_id"].unique()
    parts = []
    for chunk in np.array_split(vids, n_chunks):
        sub = ro[ro["vehicle_id"].isin(chunk)]
        parts.append(pd.concat([sub[["vehicle_id", "time_step"]], rate_features(sub, k, min_dt),
                                profile_features(sub, ref, k, n_early)], axis=1))
        del sub
        free_memory()
    return pd.concat(parts).loc[ro.index]


class AutoSkewTransformer(BaseEstimator, TransformerMixin):
    """Per-feature transformation that minimises |skewness| on the training data.

    Candidates: none, square root, log, reciprocal, Box-Cox, Yeo-Johnson. Left-skewed features are
    mirrored first (max + 1 - x). Shift, mirroring and lambda are estimated in fit() only and applied
    unchanged in transform().
    """
    CANDIDATES = ("none", "sqrt", "log", "inverse", "boxcox", "yeojohnson")

    def __init__(self, sample: int = 200_000, random_state: int = 0):
        self.sample = sample
        self.random_state = random_state

    @staticmethod
    def _apply(x, kind, lam):
        if kind == "none":
            return x
        if kind == "sqrt":
            return np.sqrt(x)
        if kind == "log":
            return np.log(x)
        if kind == "inverse":
            return 1.0 / x
        if kind == "boxcox":
            return stats.boxcox(x, lmbda=lam)
        if kind == "yeojohnson":
            return stats.yeojohnson(x, lmbda=lam)
        raise ValueError(kind)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.params_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[np.isfinite(col)]
            if len(col) > self.sample:
                col = rng.choice(col, self.sample, replace=False)
            sk0 = stats.skew(col) if col.std() > 0 else 0.0
            mirror = sk0 < 0
            mx = col.max() if len(col) else 0.0
            z = (mx + 1 - col) if mirror else col
            # shift into the positive range by a small margin relative to the spread instead of a fixed +1,
            # otherwise e.g. a divergence in [0, 1] would be compressed to [1, 2]
            shift = (-z.min() + 0.05 * (z.std() if z.std() > 0 else 1.0)) if z.min() <= 0 else 0.0
            z = z + shift
            zmin = z.min()
            best = ("none", None, abs(sk0))
            for kind in self.CANDIDATES[1:]:
                try:
                    if kind == "boxcox":
                        lam = float(np.clip(stats.boxcox(z)[1], -2, 2))   # extreme lambdas are unstable
                    elif kind == "yeojohnson":
                        lam = float(np.clip(stats.yeojohnson(z)[1], -2, 2))
                    else:
                        lam = None
                    zt = self._apply(z, kind, lam)
                    s = abs(stats.skew(zt))
                    if np.isfinite(s) and s < best[2] - 1e-9:
                        best = (kind, lam, s)
                except Exception:
                    continue
            self.params_.append(dict(kind=best[0], lam=best[1], mirror=mirror, max=mx,
                                     shift=shift, zmin=zmin, skew_before=sk0, skew_after=best[2]
                                     if best[0] != "none" else sk0))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64).copy()
        for j, p in enumerate(self.params_):
            if p["kind"] == "none":
                continue
            z = (p["max"] + 1 - X[:, j]) if p["mirror"] else X[:, j]
            z = np.clip(z + p["shift"], p["zmin"], None)  # below the training range: clip
            X[:, j] = self._apply(z, p["kind"], p["lam"])
        return X

    def report(self, names) -> pd.DataFrame:
        return pd.DataFrame([{"feature": n, "skew before": p["skew_before"],
                              "mirrored": p["mirror"], "transformation": p["kind"],
                              "λ": p["lam"], "skew after": p["skew_after"]}
                             for n, p in zip(names, self.params_)])


def increment_profiles(ro: pd.DataFrame, hists=("167", "272", "158", "397"), k: int = 5) -> pd.DataFrame:
    """Normalised increment profiles (all bins) over the last k observed readouts, carried
    forward where values are missing. Column names: p<h>_<bin>."""
    out = []
    for h in hists:
        cols = hist_cols(h)
        obs = ro[cols[0]].notna().to_numpy()
        sub = ro.loc[obs, ["vehicle_id", "time_step"] + cols]
        prev, _ = _lag_obs(sub, cols, k)
        p = _normalize_rows(np.clip(sub[cols].to_numpy(np.float32) - prev.to_numpy(np.float32), 0, None))
        vals = pd.DataFrame(p, index=sub.index, columns=[f"p{h}_{i}" for i in range(len(cols))])
        out.append(_expand_ffill(vals, obs, ro))
    return pd.concat(out, axis=1)
