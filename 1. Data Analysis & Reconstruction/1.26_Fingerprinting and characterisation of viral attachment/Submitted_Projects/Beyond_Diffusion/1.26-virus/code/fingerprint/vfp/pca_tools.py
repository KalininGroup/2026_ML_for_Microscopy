"""PCA on preprocessed fingerprint matrices, with the diagnostics required to
judge whether the projection is a reasonable representation of the data.

Conventions
-----------
* PCA is fitted on the already centred/scaled matrix, so ``PCA(whiten=False)``
  with all components is an orthogonal rotation and preserves Euclidean
  distances exactly.  ``check_isometry`` verifies this numerically; it is the
  justification for treating "no PCA" and "all components" as the same
  clustering input.
* Scores are never whitened by default: whitening would rescale low-variance
  directions, which are precisely the directions dominated by estimation
  noise in this dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA


def fit_pca(Z: pd.DataFrame, random_state: int = 42) -> PCA:
    p = PCA(n_components=min(Z.shape), svd_solver="full", random_state=random_state)
    p.fit(Z.to_numpy(dtype=float))
    return p


def scores(p: PCA, Z: pd.DataFrame, n: int | None = None) -> pd.DataFrame:
    S = p.transform(Z.to_numpy(dtype=float))
    if n is not None:
        S = S[:, :n]
    return pd.DataFrame(S, index=Z.index,
                        columns=[f"PC{i+1}" for i in range(S.shape[1])])


def variance_table(p: PCA) -> pd.DataFrame:
    ev = p.explained_variance_
    return pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(ev))],
        "eigenvalue": ev,
        "explained_variance_ratio": p.explained_variance_ratio_,
        "cumulative_ratio": np.cumsum(p.explained_variance_ratio_),
        "singular_value": p.singular_values_,
    })


def loadings(p: PCA, Z: pd.DataFrame) -> pd.DataFrame:
    """Eigenvector coefficients (unit-norm columns)."""
    return pd.DataFrame(p.components_.T, index=Z.columns,
                        columns=[f"PC{i+1}" for i in range(p.components_.shape[0])])


def correlation_loadings(p: PCA, Z: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of each input column with each component score.

    More interpretable than the raw eigenvector entries when the inputs are
    standardised but not of identical variance (e.g. under block weighting).
    """
    S = scores(p, Z)
    Zc = Z.to_numpy(dtype=float)
    Sc = S.to_numpy()
    zs = (Zc - Zc.mean(0)) / np.where(Zc.std(0) == 0, np.nan, Zc.std(0))
    ss = (Sc - Sc.mean(0)) / np.where(Sc.std(0) == 0, np.nan, Sc.std(0))
    R = zs.T @ ss / len(Zc)
    return pd.DataFrame(R, index=Z.columns, columns=S.columns)


def effective_rank(p: PCA) -> dict:
    """Participation ratio and entropy-based effective dimensionality."""
    ev = np.asarray(p.explained_variance_, dtype=float)
    ev = ev[ev > 0]
    r = ev / ev.sum()
    pr = (ev.sum() ** 2) / np.sum(ev ** 2)
    ent = float(np.exp(-np.sum(r * np.log(r))))
    return {"participation_ratio": float(pr), "entropy_effective_rank": ent,
            "n_positive_eigenvalues": int(len(ev))}


def n_components_for(p: PCA, target: float) -> int:
    c = np.cumsum(p.explained_variance_ratio_)
    return int(np.searchsorted(c, target) + 1)


def elbow_component(p: PCA) -> int:
    """Largest-distance-to-chord elbow on the scree curve (Satopaa et al.)."""
    y = np.asarray(p.explained_variance_ratio_, dtype=float)
    k = len(y)
    if k < 3:
        return k
    x = np.arange(1, k + 1, dtype=float)
    x0, y0, x1, y1 = x[0], y[0], x[-1], y[-1]
    num = np.abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0)
    den = np.hypot(y1 - y0, x1 - x0)
    return int(x[np.argmax(num / den)])


def horn_parallel_analysis(Z: pd.DataFrame, n_iter: int = 200,
                           random_state: int = 42, quantile: float = 0.95) -> pd.DataFrame:
    """Parallel analysis: compare observed eigenvalues with those obtained after
    independently permuting each column (destroys correlation, keeps margins)."""
    rng = np.random.default_rng(random_state)
    X = Z.to_numpy(dtype=float)
    obs = fit_pca(Z).explained_variance_
    null = np.empty((n_iter, len(obs)))
    for i in range(n_iter):
        P = np.column_stack([rng.permutation(col) for col in X.T])
        p = PCA(n_components=min(P.shape), svd_solver="full")
        p.fit(P)
        ev = p.explained_variance_
        null[i, :len(ev)] = ev
    thr = np.quantile(null, quantile, axis=0)
    return pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(obs))],
        "observed_eigenvalue": obs,
        "null_mean": null.mean(0),
        f"null_q{int(quantile*100)}": thr,
        "retained": obs > thr,
    })


def check_isometry(Z: pd.DataFrame, p: PCA, n_pairs: int = 20000,
                   random_state: int = 42) -> dict:
    """Confirm that the unwhitened all-component projection is an isometry."""
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(Z), size=min(len(Z), 1500), replace=False)
    A = Z.to_numpy(dtype=float)[idx]
    B = p.transform(A)
    da, db = pdist(A), pdist(B)
    if len(da) > n_pairs:
        sel = rng.choice(len(da), n_pairs, replace=False)
        da, db = da[sel], db[sel]
    denom = np.where(da > 0, da, np.nan)
    return {
        "n_pairs": int(len(da)),
        "max_abs_distance_difference": float(np.nanmax(np.abs(da - db))),
        "max_abs_relative_difference": float(np.nanmax(np.abs(da - db) / denom)),
        "pearson_r": float(np.corrcoef(da, db)[0, 1]),
    }


def qc_association(S: pd.DataFrame, QC: pd.DataFrame,
                   columns: list[str]) -> pd.DataFrame:
    """Spearman correlation of each component with technical QC covariates."""
    rows = []
    for q in columns:
        if q not in QC.columns:
            continue
        v = QC[q].reindex(S.index)
        if not np.issubdtype(v.dtype, np.number):
            continue
        ok = v.notna().to_numpy()
        for c in S.columns:
            rho, pv = spearmanr(S[c].to_numpy()[ok], v.to_numpy(dtype=float)[ok])
            rows.append({"qc_variable": q, "component": c, "n": int(ok.sum()),
                         "spearman_rho": float(rho), "p_value": float(pv)})
    return pd.DataFrame(rows)
