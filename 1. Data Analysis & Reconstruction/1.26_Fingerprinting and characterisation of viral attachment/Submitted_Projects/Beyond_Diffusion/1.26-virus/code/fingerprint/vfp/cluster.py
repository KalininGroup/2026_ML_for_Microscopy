"""Clustering algorithms, internal validation and partition comparison."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, normalized_mutual_info_score,
                             silhouette_samples, silhouette_score)
from sklearn.mixture import GaussianMixture

try:
    import hdbscan as _hdbscan
    HAVE_HDBSCAN = True
except Exception:                                   # pragma: no cover
    _hdbscan = None
    HAVE_HDBSCAN = False

SILHOUETTE_MAX_N = 6000     # exact silhouette is O(n^2); the sample is 5000


# ------------------------------------------------------------------ fitting
@dataclass
class ClusterResult:
    algorithm: str
    params: dict
    labels: np.ndarray
    model: Any = None

    @property
    def n_clusters(self) -> int:
        return int(len({l for l in self.labels if l >= 0}))

    @property
    def noise_fraction(self) -> float:
        return float(np.mean(self.labels < 0))


def fit_kmeans(X: np.ndarray, k: int, seed: int = 42, n_init: int = 50) -> ClusterResult:
    m = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    lab = m.fit_predict(X)
    return ClusterResult("kmeans", {"k": k, "seed": seed, "n_init": n_init}, lab, m)


def fit_gmm(X: np.ndarray, k: int, covariance_type: str = "full",
            seed: int = 42, n_init: int = 10) -> ClusterResult:
    m = GaussianMixture(n_components=k, covariance_type=covariance_type,
                        n_init=n_init, random_state=seed, reg_covar=1e-6)
    m.fit(X)
    lab = m.predict(X)
    return ClusterResult("gmm", {"k": k, "covariance_type": covariance_type,
                                 "seed": seed, "n_init": n_init}, lab, m)


def fit_ward(X: np.ndarray, k: int) -> ClusterResult:
    m = AgglomerativeClustering(n_clusters=k, linkage="ward")
    lab = m.fit_predict(X)
    return ClusterResult("ward", {"k": k, "linkage": "ward"}, lab, m)


def fit_hdbscan(X: np.ndarray, min_cluster_size: int, min_samples: int | None = None,
                cluster_selection_method: str = "eom") -> ClusterResult:
    if not HAVE_HDBSCAN:
        raise RuntimeError("hdbscan is not installed")
    m = _hdbscan.HDBSCAN(min_cluster_size=int(min_cluster_size),
                         min_samples=None if min_samples is None else int(min_samples),
                         cluster_selection_method=cluster_selection_method,
                         prediction_data=True)
    lab = m.fit_predict(X)
    return ClusterResult("hdbscan",
                         {"min_cluster_size": int(min_cluster_size),
                          "min_samples": min_samples,
                          "cluster_selection_method": cluster_selection_method},
                         lab, m)


# -------------------------------------------------------------- validation
def internal_metrics(X: np.ndarray, res: ClusterResult, seed: int = 42) -> dict:
    """Internal validation indices.

    For HDBSCAN the indices are computed on the clustered points only (noise
    excluded) and the noise fraction is reported alongside, because silhouette
    is undefined for a noise "cluster".
    """
    lab = res.labels
    mask = lab >= 0
    Xc, lc = X[mask], lab[mask]
    out = {
        "n_clusters": res.n_clusters,
        "n_points": int(len(lab)),
        "n_clustered": int(mask.sum()),
        "noise_fraction": res.noise_fraction,
        "silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan,
        "bic": np.nan, "aic": np.nan, "inertia": np.nan,
        "min_cluster_size": np.nan, "max_cluster_size": np.nan,
        "size_imbalance": np.nan,
    }
    if res.n_clusters >= 2 and mask.sum() > res.n_clusters:
        if len(Xc) > SILHOUETTE_MAX_N:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(Xc), SILHOUETTE_MAX_N, replace=False)
            out["silhouette"] = float(silhouette_score(Xc[sel], lc[sel]))
            out["silhouette_subsampled"] = True
        else:
            out["silhouette"] = float(silhouette_score(Xc, lc))
        out["calinski_harabasz"] = float(calinski_harabasz_score(Xc, lc))
        out["davies_bouldin"] = float(davies_bouldin_score(Xc, lc))
        sizes = np.bincount(lc)
        sizes = sizes[sizes > 0]
        out["min_cluster_size"] = int(sizes.min())
        out["max_cluster_size"] = int(sizes.max())
        out["size_imbalance"] = float(sizes.max() / sizes.min())
    if res.algorithm == "gmm" and res.model is not None:
        out["bic"] = float(res.model.bic(X))
        out["aic"] = float(res.model.aic(X))
        out["log_likelihood"] = float(res.model.score(X) * len(X))
    if res.algorithm == "kmeans" and res.model is not None:
        out["inertia"] = float(res.model.inertia_)
    return out


def silhouette_by_cluster(X: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    mask = labels >= 0
    if len({l for l in labels[mask]}) < 2:
        return pd.DataFrame(columns=["cluster", "n", "mean_silhouette"])
    s = silhouette_samples(X[mask], labels[mask])
    df = pd.DataFrame({"cluster": labels[mask], "silhouette": s})
    return (df.groupby("cluster")["silhouette"]
              .agg(n="size", mean_silhouette="mean", median_silhouette="median")
              .reset_index())


def gap_statistic(X: np.ndarray, k_range, n_refs: int = 20,
                  seed: int = 42) -> pd.DataFrame:
    """Tibshirani gap statistic with uniform references on the data's bounding
    box in the principal-component frame."""
    rng = np.random.default_rng(seed)
    Xc = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    Xp = Xc @ Vt.T
    lo, hi = Xp.min(0), Xp.max(0)

    def wk(A, k):
        m = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(A)
        return np.log(m.inertia_) if m.inertia_ > 0 else -np.inf

    rows = []
    for k in k_range:
        obs = wk(X, k)
        ref = np.array([wk((rng.uniform(lo, hi, size=Xp.shape)) @ Vt + X.mean(0), k)
                        for _ in range(n_refs)])
        rows.append({"k": k, "log_wk": obs, "ref_mean": ref.mean(),
                     "gap": ref.mean() - obs,
                     "sk": ref.std(ddof=1) * np.sqrt(1 + 1 / n_refs)})
    return pd.DataFrame(rows)


# -------------------------------------------------------------- comparison
def compare_partitions(a: np.ndarray, b: np.ndarray, exclude_noise: bool = True) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    m = np.ones(len(a), dtype=bool)
    if exclude_noise:
        m = (a >= 0) & (b >= 0)
    if m.sum() < 2:
        return {"n": int(m.sum()), "ari": np.nan, "nmi": np.nan}
    return {"n": int(m.sum()),
            "ari": float(adjusted_rand_score(a[m], b[m])),
            "nmi": float(normalized_mutual_info_score(a[m], b[m]))}


def overlap_matrix(a: np.ndarray, b: np.ndarray,
                   name_a: str = "A", name_b: str = "B") -> pd.DataFrame:
    return pd.crosstab(pd.Series(a, name=name_a), pd.Series(b, name=name_b))


# ---------------------------------------------------------------- sweeping
def sweep(X: np.ndarray, k_range, seed: int = 42,
          hdbscan_grid: list[tuple[int, int | None]] | None = None,
          algorithms=("kmeans", "gmm", "ward", "hdbscan"),
          gmm_covariances=("full", "diag")) -> tuple[pd.DataFrame, dict]:
    """Run the full algorithm grid on one matrix; return metrics and labels."""
    rows, labels = [], {}

    def record(key, res):
        labels[key] = res.labels
        m = internal_metrics(X, res, seed)
        m.update(algorithm=res.algorithm, key=key, **{f"param_{k}": v
                                                      for k, v in res.params.items()})
        rows.append(m)

    for k in k_range:
        if "kmeans" in algorithms:
            record(f"kmeans_k{k}", fit_kmeans(X, k, seed))
        if "ward" in algorithms:
            record(f"ward_k{k}", fit_ward(X, k))
        if "gmm" in algorithms:
            for cov in gmm_covariances:
                try:
                    record(f"gmm_{cov}_k{k}", fit_gmm(X, k, cov, seed))
                except Exception as e:                    # pragma: no cover
                    rows.append({"algorithm": "gmm", "key": f"gmm_{cov}_k{k}",
                                 "error": str(e)})
    if "hdbscan" in algorithms and HAVE_HDBSCAN:
        for mcs, ms in (hdbscan_grid or []):
            record(f"hdbscan_mcs{mcs}_ms{ms}", fit_hdbscan(X, mcs, ms))
    return pd.DataFrame(rows), labels
