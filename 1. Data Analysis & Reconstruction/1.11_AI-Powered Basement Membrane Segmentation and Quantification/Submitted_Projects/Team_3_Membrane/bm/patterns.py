"""Cluster membrane stretches and flag outliers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SHAPE_FEATURES = ["waviness", "n_bulges", "n_branch_points"]
FEATURES = [*SHAPE_FEATURES, "thickness_median_nm", "thickness_cv"]


def _clean_stem(image_name: str) -> str:
    return re.split(r"_[Bb]asal", image_name)[0]


def add_thickness_features(
    stretches: pd.DataFrame,
    thickness_path: Path,
    radius_nm: float = 500.0,
    min_points: int = 5,
) -> pd.DataFrame:
    """Join the thickness measurements to each 1 um stretch.

    For each stretch, find thickness points from the same image within
    *radius_nm* of the stretch centre (excluding coarse_sampling rows),
    then compute median and CV.
    """
    tk = pd.read_csv(thickness_path)
    tk = tk[tk["coarse_sampling"] != 1].copy()

    stretches = stretches.copy()
    stretches["thickness_median_nm"] = np.nan
    stretches["thickness_cv"] = np.nan

    for image_name in stretches["image"].unique():
        stem = _clean_stem(image_name)
        tk_img = tk[tk["image"] == stem]
        if tk_img.empty:
            continue

        s_mask = stretches["image"] == image_name
        s_rows = stretches.loc[s_mask]
        pixel_size_nm = s_rows["pixel_size_nm"].iloc[0]

        radius_px = radius_nm / pixel_size_nm

        tk_coords = tk_img[["row", "col"]].values.astype(float)
        tree = cKDTree(tk_coords)

        for idx, srow in s_rows.iterrows():
            center = np.array([srow["center_row"], srow["center_col"]])
            hits = tree.query_ball_point(center, radius_px)
            if len(hits) < min_points:
                continue
            vals = tk_img.iloc[hits]["thickness_nm"].values
            med = float(np.median(vals))
            cv = float(np.std(vals) / np.mean(vals)) if np.mean(vals) > 0 else np.nan
            stretches.at[idx, "thickness_median_nm"] = med
            stretches.at[idx, "thickness_cv"] = cv

    return stretches


def cluster_stretches(
    df: pd.DataFrame,
    seed: int = 42,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, Any, Any, int, dict[int, float]]:
    """Standardise, PCA, k-means, and isolation-forest on *df*.

    Stretches missing any feature value are excluded from clustering and
    marked with ``cluster = -1``, ``outlier = False``.

    Returns
    -------
    df : DataFrame
        Input with added columns: ``pc1``, ``pc2``, ``cluster``, ``outlier``.
    pca : PCA
        Fitted PCA object.
    scaler : StandardScaler
        Fitted scaler.
    best_k : int
        Number of clusters with highest silhouette score.
    scores : dict
        ``{k: silhouette_score}`` for each k tried.
    """
    features = FEATURES if features is None else features
    df = df.copy()
    has_features = df[features].notna().all(axis=1)
    df_cluster = df[has_features].copy()
    df_no = df[~has_features].copy()

    if len(df_no):
        df_no["pc1"] = np.nan
        df_no["pc2"] = np.nan
        df_no["cluster"] = -1
        df_no["outlier"] = False

    X = df_cluster[features].values.astype(float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    pca = PCA(n_components=2, random_state=seed)
    pcs = pca.fit_transform(X_std)
    df_cluster["pc1"] = pcs[:, 0]
    df_cluster["pc2"] = pcs[:, 1]

    scores: dict[int, float] = {}
    best_k, best_score = 3, -1.0
    for k in (3, 4, 5):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X_std)
        s = float(silhouette_score(X_std, labels))
        scores[k] = s
        if s > best_score:
            best_k, best_score = k, s

    km_best = KMeans(n_clusters=best_k, random_state=seed, n_init=10)
    df_cluster["cluster"] = km_best.fit_predict(X_std)

    iso = IsolationForest(contamination=0.05, random_state=seed)
    df_cluster["outlier"] = iso.fit_predict(X_std) == -1

    df_out = pd.concat([df_cluster, df_no], ignore_index=True)
    return df_out, pca, scaler, best_k, scores
