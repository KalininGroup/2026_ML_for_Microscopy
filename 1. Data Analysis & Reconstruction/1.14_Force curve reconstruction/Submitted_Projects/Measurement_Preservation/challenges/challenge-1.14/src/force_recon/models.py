"""Curve reconstruction models: linear, PCHIP, natural cubic spline, low-rank ridge-PCA."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


def fit_pca(X: np.ndarray, n_components: int) -> dict:
    """PCA of training curves X (n x S) in nN; returns deterministic orthonormal basis (S x r)."""
    X = np.asarray(X, dtype=np.float64)
    n, samples = X.shape
    r = int(min(n_components, n - 1, samples))
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(n - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    basis = evecs[:, order][:, :r].copy()
    # deterministic sign: largest-magnitude loading positive
    for j in range(r):
        i = int(np.argmax(np.abs(basis[:, j])))
        if basis[i, j] < 0:
            basis[:, j] *= -1.0
    total_var = float(evals.sum())
    return {
        "mean": mean,
        "basis": basis,
        "explained_variance": evals[:r].tolist(),
        "explained_variance_ratio": (evals[:r] / total_var).tolist() if total_var > 0 else [0.0] * r,
        "cumulative_variance_ratio": np.cumsum(evals[:r] / total_var).tolist() if total_var > 0 else [0.0] * r,
        "n_train": int(n),
        "n_samples": int(samples),
        "rank": r,
    }


def pca_reconstruct(observed: np.ndarray, mask: np.ndarray, model: dict, rank: int, ridge: float) -> np.ndarray:
    """Estimate PCA coefficients from retained samples only and reconstruct full curves.

    observed: (n, k) retained force values in nN; mask: (k,) retained sample indices.
    Solves (U_O^T U_O + lambda I) a = U_O^T (y_O - mu_O), pred = mu + U a.
    """
    basis = model["basis"][:, : int(rank)]
    mean = model["mean"]
    mask = np.asarray(mask, dtype=int)
    Uo = basis[mask, :]
    A = Uo.T @ Uo + float(ridge) * np.eye(basis.shape[1])
    rhs = (observed - mean[mask]) @ Uo
    coef = np.linalg.solve(A, rhs.T).T
    return mean[None, :] + coef @ basis.T


def reconstruct_linear(observed: np.ndarray, mask: np.ndarray, samples: int) -> np.ndarray:
    t = np.arange(samples, dtype=np.float64)
    x = np.asarray(mask, dtype=np.float64)
    idx = np.searchsorted(x, t, side="right").clip(1, len(x) - 1)
    left = idx - 1
    right = idx
    w = (t - x[left]) / (x[right] - x[left])
    return observed[:, left] * (1.0 - w) + observed[:, right] * w


def reconstruct(method: str, original: np.ndarray, mask: np.ndarray, model: dict | None = None,
                rank: int | None = None, ridge: float | None = None) -> np.ndarray:
    """Reconstruct full curves (n x S) from retained samples original[:, mask]."""
    samples = original.shape[1]
    observed = original[:, mask]
    if method == "linear":
        return reconstruct_linear(observed, mask, samples)
    if method == "pchip":
        t = np.arange(samples, dtype=np.float64)
        return PchipInterpolator(mask, observed, axis=1)(t)
    if method == "cubic":
        t = np.arange(samples, dtype=np.float64)
        return CubicSpline(mask, observed, axis=1, bc_type="natural")(t)
    if method == "pca":
        if model is None or rank is None or ridge is None:
            raise ValueError("PCA reconstruction needs model, rank and ridge")
        return pca_reconstruct(observed, mask, model, rank, ridge)
    raise ValueError(f"unknown method {method!r}")


def select_pca_hyperparams(model: dict, X_val: np.ndarray, mask: np.ndarray,
                           rank_candidates: list[int], ridge_candidates: list[float]) -> dict:
    """Training-only validation selection of PCA rank and ridge for a given mask and fraction."""
    k = len(mask)
    best = None
    for r_cand in sorted(rank_candidates):
        rank = int(min(r_cand, k - 1, model["basis"].shape[1]))
        if rank < 1:
            continue
        for ridge in sorted(ridge_candidates):
            pred = pca_reconstruct(X_val[:, mask], mask, model, rank, ridge)
            rmse = float(np.sqrt(np.mean((pred - X_val) ** 2, axis=1)).mean())
            cand = (rmse, rank, float(ridge))
            if best is None or cand[0] < best["val_rmse"] - 1e-12:
                best = {"val_rmse": rmse, "rank": rank, "ridge": float(ridge)}
    if best is None:
        raise RuntimeError("no valid PCA hyperparameter candidate")
    return best
