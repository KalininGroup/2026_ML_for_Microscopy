"""Region-level (patch) anomaly detection, fitted per ROI across all variants (unsupervised)."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from ..quality_metrics.structural import block_mean, boundary_of


def _robust(X):
    med = np.median(X, 0)
    mad = 1.4826 * np.median(np.abs(X - med), 0)
    mad = np.where(mad < 1e-9, X.std(0) + 1e-9, mad)
    return (X - med) / mad


def anomaly_scores(X, method="isolation_forest", seed=0):
    """Higher = more anomalous. Returned on a 0-1 rank scale so methods are comparable."""
    X = np.nan_to_num(np.asarray(X, float))
    n = len(X)
    if n < 5:
        return np.zeros(n)
    Z = _robust(X)
    if method == "robust":
        s = np.sqrt((Z ** 2).mean(1))
    elif method == "lof":
        lof = LocalOutlierFactor(n_neighbors=min(20, n - 1))
        lof.fit_predict(Z)
        s = -lof.negative_outlier_factor_
    elif method == "isolation_forest":
        s = -IsolationForest(n_estimators=100, random_state=seed).fit(Z).score_samples(Z)
    elif method == "ensemble":
        return np.mean([anomaly_scores(X, m, seed) for m in ("isolation_forest", "lof", "robust")], axis=0)
    else:
        raise ValueError(method)
    return (rankdata(s) - 1) / max(n - 1, 1)


def patch_size_for(shape, cfg):
    p = cfg["spatial"]["patch_2d" if len(shape) == 2 else "patch_3d"]
    return max(4, min(p, min(shape) // 4))


def patch_features(img, grad, mask, dmap, p):
    b = boundary_of(mask).astype(np.float32)
    gb = block_mean(grad * b, p) / (block_mean(b, p) + 1e-6)
    feats = [block_mean(mask, p), block_mean(b, p), gb, block_mean(img, p),
             np.sqrt(np.clip(block_mean(img * img, p) - block_mean(img, p) ** 2, 0, None))]
    if dmap is not None:
        feats.append(block_mean(dmap, p))
    F = np.stack([f.ravel() for f in feats], 1)
    return F, feats[0].shape


def compute_anomaly(img, grad, masks: dict, dmap, cfg):
    """Returns (variant -> scalar score, variant -> patch-grid map, patch size)."""
    p = patch_size_for(img.shape, cfg)
    method, top, seed = cfg["anomaly"]["method"], cfg["anomaly"]["top_fraction"], cfg["anomaly"]["seed"]
    names = list(masks)
    feats, grid = [], None
    for n in names:
        F, grid = patch_features(img, grad, masks[n], dmap, p)
        feats.append(F)
    allF = np.vstack(feats)
    s = anomaly_scores(allF, method, seed)
    per, maps, k = {}, {}, len(feats[0])
    for i, n in enumerate(names):
        si = s[i * k:(i + 1) * k]
        per[n] = float(np.sort(si)[::-1][:max(1, int(np.ceil(top * k)))].mean())
        maps[n] = si.reshape(grid)
    return per, maps, p


def upsample_grid(gridmap, p, shape):
    out = gridmap
    for ax in range(gridmap.ndim):
        out = np.repeat(out, p, axis=ax)
    full = np.zeros(shape, dtype=out.dtype)
    full[tuple(slice(0, s) for s in out.shape)] = out
    return full
