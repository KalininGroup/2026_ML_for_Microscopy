"""Clustering and scalable cluster-quality metrics for the full dataset.

A dense 77,184 x 77,184 distance matrix is never formed.  Two silhouette
estimators are provided and are kept rigorously distinct:

``sampled_silhouette``
    The conventional sampled silhouette: a fixed reproducible random sample of
    the eligible population serves as *both* the evaluated set and the distance
    reference.  Cheap, used to screen every partition.  Biased when clusters
    are unevenly represented in the sample.

``stratified_silhouette``
    Exact individual silhouette values for a stratified subset of evaluation
    points, measured against the **full** eligible population.  Up to
    ``max_per_cluster`` members are drawn per cluster (all of them if the
    cluster is smaller), distances are accumulated in chunks, and the overall
    value is a population-weighted combination of the per-cluster means.  A
    cluster evaluated in full has no sampling uncertainty.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

CHUNK = 2048


@dataclass
class Partition:
    labels: pd.Series
    algorithm: str
    params: dict
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------- algorithms
def fit_kmeans(S: pd.DataFrame, k: int, seed: int = 42, n_init: int = 10) -> Partition:
    m = KMeans(n_clusters=k, n_init=n_init, random_state=seed, max_iter=500, tol=1e-5)
    lab = m.fit_predict(S.to_numpy(float))
    return Partition(pd.Series(lab, index=S.index, name="cluster"), "kmeans",
                     dict(k=k, seed=seed, n_init=n_init),
                     dict(inertia=float(m.inertia_), n_iter=int(m.n_iter_),
                          converged=bool(m.n_iter_ < 500),
                          centroids=m.cluster_centers_))


def fit_gmm(S: pd.DataFrame, k: int, seed: int = 42, n_init: int = 3) -> Partition:
    X = S.to_numpy(float)
    m = GaussianMixture(n_components=k, covariance_type="full", random_state=seed,
                        n_init=n_init, max_iter=500, reg_covar=1e-6,
                        init_params="kmeans")
    m.fit(X)
    lab = m.predict(X)
    proba = m.predict_proba(X)
    counts = np.bincount(lab, minlength=k)
    # numerically pathological / collapsed components
    dets = np.array([np.linalg.det(c) for c in m.covariances_])
    conds = np.array([np.linalg.cond(c) for c in m.covariances_])
    return Partition(pd.Series(lab, index=S.index, name="cluster"), "gmm",
                     dict(k=k, seed=seed, n_init=n_init, covariance_type="full"),
                     dict(bic=float(m.bic(X)), aic=float(m.aic(X)),
                          log_likelihood=float(m.score(X) * len(X)),
                          converged=bool(m.converged_), n_iter=int(m.n_iter_),
                          weights=m.weights_,
                          mean_max_proba=float(proba.max(axis=1).mean()),
                          frac_confident_0_9=float((proba.max(axis=1) >= 0.9).mean()),
                          n_empty_components=int((counts == 0).sum()),
                          min_component_weight=float(m.weights_.min()),
                          max_covariance_condition=float(np.nanmax(conds)),
                          min_covariance_determinant=float(np.nanmin(dets)),
                          proba=proba))


def fit_hdbscan(S: pd.DataFrame, min_cluster_size: int, min_samples: int) -> Partition:
    import hdbscan
    m = hdbscan.HDBSCAN(min_cluster_size=int(min_cluster_size),
                        min_samples=int(min_samples),
                        cluster_selection_method="eom",
                        prediction_data=True, core_dist_n_jobs=1)
    lab = m.fit_predict(S.to_numpy(float))
    pers = getattr(m, "cluster_persistence_", np.array([]))
    return Partition(pd.Series(lab, index=S.index, name="cluster"), "hdbscan",
                     dict(min_cluster_size=int(min_cluster_size),
                          min_samples=int(min_samples),
                          cluster_selection_method="eom"),
                     dict(noise_fraction=float((lab == -1).mean()),
                          n_clusters=int(len(set(lab)) - (1 if -1 in lab else 0)),
                          mean_persistence=float(np.mean(pers)) if len(pers) else np.nan,
                          min_persistence=float(np.min(pers)) if len(pers) else np.nan,
                          persistence=pers,
                          probabilities=m.probabilities_,
                          outlier_scores=getattr(m, "outlier_scores_", None),
                          model=m))


# ------------------------------------------------------------- silhouettes
def silhouette_sample_index(index: pd.Index, n: int, seed: int) -> pd.Index:
    """Reproducible evaluation sample, shared by every partition on the same
    eligible population."""
    if len(index) <= n:
        return index
    rng = np.random.default_rng(seed)
    return index[np.sort(rng.choice(len(index), size=n, replace=False))]


def sampled_silhouette(S: pd.DataFrame, labels: pd.Series, sample: pd.Index,
                       seed: int = 42) -> dict:
    """Conventional sampled silhouette: sample is both evaluated and reference."""
    lab = labels.loc[sample]
    keep = lab != -1
    lab = lab[keep]
    sub = S.loc[lab.index]
    sizes = lab.value_counts()
    out = dict(silhouette_sample_n=int(len(lab)), silhouette_seed=seed,
               silhouette_method="sampled_both_sides",
               n_clusters_in_sample=int(lab.nunique()),
               min_cluster_n_in_sample=int(sizes.min()) if len(sizes) else 0,
               n_clusters_under_10_in_sample=int((sizes < 10).sum()))
    if lab.nunique() < 2 or len(lab) < 10:
        out["silhouette"] = np.nan
        out["silhouette_reliable"] = False
        return out
    out["silhouette"] = float(silhouette_score(sub.to_numpy(float), lab.to_numpy()))
    # a cluster with <10 sampled members gives an unreliable contribution
    out["silhouette_reliable"] = bool(sizes.min() >= 10)
    return out


def stratified_silhouette(S: pd.DataFrame, labels: pd.Series,
                          max_per_cluster: int = 500, seed: int = 42):
    """Exact silhouettes for a stratified evaluation subset against the full
    eligible population.

    Returns ``(summary_dict, per_cluster_frame)``.
    """
    lab = labels[labels != -1]
    X = S.loc[lab.index].to_numpy(float)
    y = lab.to_numpy()
    uniq = np.unique(y)
    if len(uniq) < 2:
        return dict(silhouette_population_weighted=np.nan,
                    silhouette_equal_cluster_weighted=np.nan,
                    method="stratified_full_reference", n_evaluated=0), pd.DataFrame()

    rng = np.random.default_rng(seed)
    members = {c: np.flatnonzero(y == c) for c in uniq}
    sizes = {c: len(v) for c, v in members.items()}
    N = sum(sizes.values())

    eval_idx, eval_lab = [], []
    for c in uniq:
        m = members[c]
        take = m if len(m) <= max_per_cluster else rng.choice(m, max_per_cluster, replace=False)
        eval_idx.append(np.sort(take))
        eval_lab.append(np.full(len(take), c))
    eval_idx = np.concatenate(eval_idx)
    eval_lab = np.concatenate(eval_lab)

    # mean distance from each evaluation point to every cluster, in chunks
    means = np.zeros((len(eval_idx), len(uniq)), dtype=float)
    for ci, c in enumerate(uniq):
        M = X[members[c]]
        acc = np.zeros(len(eval_idx))
        for s in range(0, len(M), CHUNK):
            block = M[s:s + CHUNK]
            d = np.sqrt(np.maximum(
                ((X[eval_idx] ** 2).sum(1)[:, None]
                 + (block ** 2).sum(1)[None, :]
                 - 2 * X[eval_idx] @ block.T), 0.0))
            acc += d.sum(axis=1)
        means[:, ci] = acc / sizes[c]

    pos = {c: i for i, c in enumerate(uniq)}
    own = np.array([pos[c] for c in eval_lab])
    a = np.empty(len(eval_idx))
    b = np.empty(len(eval_idx))
    for i in range(len(eval_idx)):
        n_own = sizes[eval_lab[i]]
        # exclude self (distance 0) from the own-cluster mean
        a[i] = (means[i, own[i]] * n_own / (n_own - 1)) if n_own > 1 else 0.0
        other = np.delete(means[i], own[i])
        b[i] = other.min() if len(other) else np.nan
    sil = np.where(np.maximum(a, b) > 0, (b - a) / np.maximum(a, b), 0.0)

    rows = []
    for c in uniq:
        m = eval_lab == c
        v = sil[m]
        n_eval, n_mem = int(m.sum()), sizes[c]
        full = n_eval >= n_mem
        sd = float(np.std(v, ddof=1)) if n_eval > 1 else np.nan
        # finite-population corrected standard error of the cluster mean
        se = (0.0 if full else
              (sd / np.sqrt(n_eval) * np.sqrt(max(0.0, (n_mem - n_eval) / (n_mem - 1)))
               if n_eval > 1 and n_mem > 1 else np.nan))
        rows.append(dict(cluster=int(c), n_members=n_mem, n_evaluated=n_eval,
                         fully_evaluated=full, mean_silhouette=float(v.mean()),
                         median_silhouette=float(np.median(v)), sd_silhouette=sd,
                         se_mean=se, pct_negative=float(100 * (v < 0).mean()),
                         population_weight=n_mem / N))
    PC = pd.DataFrame(rows)
    summary = dict(
        method="stratified_full_reference",
        silhouette_population_weighted=float((PC.mean_silhouette * PC.population_weight).sum()),
        silhouette_equal_cluster_weighted=float(PC.mean_silhouette.mean()),
        n_evaluated=int(len(eval_idx)), n_reference=int(N),
        max_per_cluster=max_per_cluster,
        n_clusters_fully_evaluated=int(PC.fully_evaluated.sum()),
        max_se_cluster_mean=float(np.nanmax(PC.se_mean)) if len(PC) else np.nan)
    return summary, PC


# ------------------------------------------------------------------ metrics
def internal_metrics(S: pd.DataFrame, part: Partition, sample: pd.Index,
                     seed: int = 42) -> dict:
    lab = part.labels
    assigned = lab[lab != -1]
    n = len(lab)
    sizes = assigned.value_counts().sort_index()
    out = dict(n_points=n, n_assigned=len(assigned),
               noise_fraction=float((lab == -1).mean()),
               n_clusters=int(assigned.nunique()),
               min_cluster_size=int(sizes.min()) if len(sizes) else 0,
               max_cluster_size=int(sizes.max()) if len(sizes) else 0,
               min_cluster_prevalence=float(sizes.min() / n) if len(sizes) else 0.0,
               size_imbalance=float(sizes.max() / sizes.min()) if len(sizes) and sizes.min() else np.nan)
    out.update(sampled_silhouette(S, lab, sample, seed))
    if out["n_clusters"] >= 2:
        A = S.loc[assigned.index].to_numpy(float)
        y = assigned.to_numpy()
        out["calinski_harabasz"] = float(calinski_harabasz_score(A, y))
        out["davies_bouldin"] = float(davies_bouldin_score(A, y))
        # within-cluster dispersion (mean squared distance to the centroid)
        disp = []
        for c in np.unique(y):
            M = A[y == c]
            disp.append(float(((M - M.mean(0)) ** 2).sum(1).mean()))
        out["within_cluster_dispersion_mean"] = float(np.mean(disp))
        out["within_cluster_dispersion_max"] = float(np.max(disp))
    else:
        out.update(calinski_harabasz=np.nan, davies_bouldin=np.nan,
                   within_cluster_dispersion_mean=np.nan,
                   within_cluster_dispersion_max=np.nan)
    for k in ("bic", "aic", "log_likelihood", "converged", "n_iter", "inertia",
              "mean_max_proba", "frac_confident_0_9", "n_empty_components",
              "min_component_weight", "max_covariance_condition",
              "min_covariance_determinant", "mean_persistence", "min_persistence"):
        if k in part.extra:
            out[k] = part.extra[k]
    return out


# ------------------------------------------------------------- screening
def screening_status(m: dict) -> tuple[str, str]:
    """Project-specific pragmatic screening categories (not universal
    thresholds).  Silhouette alone never removes a model from the record."""
    reasons = []
    if m.get("n_clusters", 0) < 2:
        return "invalid_or_failed", "fewer than two clusters"
    if m.get("converged") is False:
        reasons.append("did not converge")
    if m.get("n_empty_components", 0):
        reasons.append(f"{m['n_empty_components']} empty mixture components")
    if np.isfinite(m.get("max_covariance_condition", np.nan)) and \
            m["max_covariance_condition"] > 1e12:
        reasons.append("near-singular covariance")
    if m.get("noise_fraction", 0) > 0.50:
        reasons.append(f"noise fraction {m['noise_fraction']:.2f}")
    if m.get("n_clusters", 0) > 25:
        reasons.append(f"fragmented ({m['n_clusters']} clusters)")
    if reasons:
        return "invalid_or_failed" if "did not converge" in reasons else "low_priority", \
            "; ".join(reasons)

    s = m.get("silhouette", np.nan)
    if not np.isfinite(s):
        return "borderline", "silhouette unavailable"
    if not m.get("silhouette_reliable", True):
        extra = "; sampled silhouette unreliable (a cluster has <10 sampled members)"
    else:
        extra = ""
    if s >= 0.50:
        return "strong_candidate", f"sampled silhouette {s:.3f}{extra}"
    if s >= 0.30:
        return "retain_for_interpretation", f"sampled silhouette {s:.3f}{extra}"
    if s >= 0.20:
        return "borderline", f"sampled silhouette {s:.3f}{extra}"
    if s > 0:
        return "low_priority", f"sampled silhouette {s:.3f}{extra}"
    return "invalid_or_failed", f"non-positive sampled silhouette {s:.3f}{extra}"
