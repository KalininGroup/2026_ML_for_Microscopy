"""State-conditioned multi-lag MSD, trajectory bootstrap and mobility-law fits (Stage 2).

Pairs (i, j) of observations are used only if they belong to the same track AND the same
run of constant state (a "segment"), so a lag window never straddles a labelled transition.
Lags are measured in actual frame differences (gaps handled exactly, never assumed nominal).

All estimators are built from per-track sufficient statistics S[track, k, lag] = (sum dr2, n),
so a trajectory-level bootstrap is a weighted sum over tracks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


def segment_table(df: pd.DataFrame, state_col: str = "bonds") -> pd.DataFrame:
    """Annotate a sorted single-movie frame with segment id and frame distance to segment edges."""
    tid = df["track_id"].to_numpy()
    k = df[state_col].to_numpy()
    new = np.r_[True, (tid[1:] != tid[:-1]) | (k[1:] != k[:-1])]
    seg = np.cumsum(new) - 1
    out = df.copy()
    out["seg"] = seg
    f = df["frame"].to_numpy()
    first = pd.Series(f).groupby(seg).transform("min").to_numpy()
    last = pd.Series(f).groupby(seg).transform("max").to_numpy()
    out["d_start"] = f - first     # frames since the first observation of this state-run
    out["d_end"] = last - f        # frames until the last observation of this state-run
    return out


def lag_sums(seg: pd.DataFrame, state_col: str = "bonds", max_lag: int = 20, edge_excl: int = 0) -> pd.DataFrame:
    """Sufficient statistics per (track, state, lag[frames]) from within-segment pairs.

    edge_excl > 0 drops pairs whose start is < edge_excl frames after a state change or whose end is
    < edge_excl frames before the next change (tests for transition-associated jumps/relaxation).
    """
    x, y = seg["x_um"].to_numpy(), seg["y_um"].to_numpy()
    f = seg["frame"].to_numpy()
    s = seg["seg"].to_numpy()
    k = seg[state_col].to_numpy()
    tid = seg["track_id"].to_numpy()
    ds, de = seg["d_start"].to_numpy(), seg["d_end"].to_numpy()
    parts = []
    for p in range(1, max_lag + 1):  # position shift; frame lag >= p
        ok = s[p:] == s[:-p]
        lag = f[p:] - f[:-p]
        ok &= lag <= max_lag
        if edge_excl:
            ok &= (ds[:-p] >= edge_excl) & (de[p:] >= edge_excl)
        if not ok.any():
            break
        dr2 = (x[p:] - x[:-p]) ** 2 + (y[p:] - y[:-p]) ** 2
        parts.append(pd.DataFrame({"track_id": tid[:-p][ok], "k": k[:-p][ok], "lag": lag[ok], "dr2": dr2[ok]}))
    d = pd.concat(parts, ignore_index=True)
    return d.groupby(["track_id", "k", "lag"]).agg(s_dr2=("dr2", "sum"), n=("dr2", "size")).reset_index()


def to_tensor(ls: pd.DataFrame, N: int, max_lag: int):
    """Per-track tensors S (sum dr2) and C (counts) of shape (n_tracks, N, max_lag)."""
    tracks = np.sort(ls["track_id"].unique())
    ti = np.searchsorted(tracks, ls["track_id"].to_numpy())
    S = np.zeros((len(tracks), N, max_lag))
    C = np.zeros_like(S)
    np.add.at(S, (ti, ls["k"].to_numpy() - 1, ls["lag"].to_numpy() - 1), ls["s_dr2"].to_numpy())
    np.add.at(C, (ti, ls["k"].to_numpy() - 1, ls["lag"].to_numpy() - 1), ls["n"].to_numpy())
    return tracks, S, C


def msd_from(S, C, w=None):
    """Pooled MSD[k, lag] (and pair counts) for track weights w (None = all tracks once)."""
    if w is None:
        s, c = S.sum(0), C.sum(0)
    else:
        s, c = np.tensordot(w, S, 1), np.tensordot(w, C, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c, c


def fit_line(msd, cnt, tau, lag_max, min_pairs=200):
    """Weighted LS of MSD = 4 D tau + C over lags 1..lag_max for one state.

    Var[MSD_hat(tau)] ~ MSD^2 * tau / n (exponential dr2, overlapping windows); one reweighting pass.
    Returns (D, C).
    """
    sel = (np.arange(1, len(msd) + 1) <= lag_max) & (cnt >= min_pairs) & np.isfinite(msd)
    if sel.sum() < 2:
        return np.nan, np.nan
    t, m, n = tau[sel], msd[sel], cnt[sel]
    lag_i = np.arange(1, len(msd) + 1)[sel]
    var = m ** 2 * lag_i / n
    for _ in range(2):
        W = 1 / var
        A = np.c_[4 * t, np.ones_like(t)]
        beta = np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * m))
        pred = A @ beta
        var = np.maximum(pred, 1e-9) ** 2 * lag_i / n
    return beta[0], beta[1]


def fit_all_states(msd, cnt, dt, lag_max):
    tau = dt * np.arange(1, msd.shape[1] + 1)
    out = np.array([fit_line(msd[k], cnt[k], tau, lag_max) for k in range(msd.shape[0])])
    return out[:, 0], out[:, 1]


# ------------------------------------------------------------------ mobility laws
# General form  D_k = D0 + A (k + d)^(-alpha).  Named sub-models fix some parameters.
#   A/k          independent-anchor law (official model), D_anchor = A = D_1
#   D0+A/k       1/k plus a k-independent mobility floor (noise / wobble artefact)
#   A k^-a       power law, H0: alpha = 1
#   D0+A k^-a    the generalised law requested in the brief
#   A/(k+d)      additive friction: zeta = k*zeta_anchor + zeta_particle, d = zeta_particle/zeta_anchor;
#                then D_anchor = kT/zeta_anchor = A and D_1 = A/(1+d)
PARAMS = ("D0", "A", "alpha", "d")
MODELS = {
    "A/k":       dict(D0=0.0, alpha=1.0, d=0.0),
    "D0+A/k":    dict(alpha=1.0, d=0.0),
    "A k^-a":    dict(D0=0.0, d=0.0),
    "D0+A k^-a": dict(d=0.0),
    "A/(k+d)":   dict(D0=0.0, alpha=1.0),
}
_INIT = dict(D0=0.01, A=0.5, alpha=1.0, d=0.1)
_LO = dict(D0=-0.5, A=1e-4, alpha=0.05, d=-0.9)
_HI = dict(D0=2.0, A=20.0, alpha=5.0, d=10.0)
SHARED = ("alpha", "d")      # shape parameters shared across movies in pooled fits
PER_MOVIE = ("D0", "A")      # scale parameters free per movie


def mobility(k, D0=0.0, A=1.0, alpha=1.0, d=0.0):
    return D0 + A * (k + d) ** (-alpha)


def _whitener(D, cov):
    if cov is None:
        return np.diag(1 / np.maximum(np.abs(D) * 0.05, 1e-6))
    return np.linalg.cholesky(np.linalg.inv(cov + 1e-12 * np.trace(cov) / len(D) * np.eye(len(D)))).T


def fit_mobility_pooled(k, Ds, covs, model):
    """GLS fit of one mobility model to several movies at once.

    Shape parameters (alpha, d) are shared; scale parameters (D0, A) are per movie.
    Ds: list of D_k vectors; covs: list of covariance matrices (or None).
    Returns dict with shared params, per-movie params, chi2, dof, aic.
    """
    fixed = MODELS[model]
    free_shared = [p for p in SHARED if p not in fixed]
    free_movie = [p for p in PER_MOVIE if p not in fixed]
    oks = [np.isfinite(D) for D in Ds]
    Ls = [_whitener(D[o], None if c is None else c[np.ix_(o, o)]) for D, c, o in zip(Ds, covs, oks)]
    names = free_shared + [f"{p}_{m}" for m in range(len(Ds)) for p in free_movie]
    x0 = [_INIT[p] for p in free_shared] + [(float(D[o][0]) if p == "A" else _INIT[p])
                                            for D, o in zip(Ds, oks) for p in free_movie]
    lo = [_LO[p] for p in free_shared] + [_LO[p] for _ in Ds for p in free_movie]
    hi = [_HI[p] for p in free_shared] + [_HI[p] for _ in Ds for p in free_movie]

    def params(x, m):
        par = dict(fixed)
        par.update(dict(zip(free_shared, x[:len(free_shared)])))
        off = len(free_shared) + m * len(free_movie)
        par.update(dict(zip(free_movie, x[off:off + len(free_movie)])))
        return par

    def res(x):
        return np.concatenate([L @ (D[o] - mobility(k[o], **params(x, m)))
                               for m, (D, o, L) in enumerate(zip(Ds, oks, Ls))])

    r = least_squares(res, x0, bounds=(lo, hi))
    n = sum(o.sum() for o in oks)
    chi2 = float(np.sum(r.fun ** 2))
    out = dict(model=model, chi2=chi2, dof=int(n - len(x0)), n_par=len(x0), aic=chi2 + 2 * len(x0),
               success=bool(r.success), movies=[params(r.x, m) for m in range(len(Ds))])
    for p in SHARED:
        out[p] = out["movies"][0][p]
    return out


def fit_mobility(k, D, cov=None, model="D0+A k^-a"):
    """Single-movie GLS fit (thin wrapper around the pooled fitter)."""
    r = fit_mobility_pooled(k, [D], [cov], model)
    return dict(**r["movies"][0], chi2=r["chi2"], dof=r["dof"], aic=r["aic"], success=r["success"])
