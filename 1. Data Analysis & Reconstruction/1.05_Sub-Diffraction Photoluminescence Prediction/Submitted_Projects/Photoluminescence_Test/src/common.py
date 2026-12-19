"""Shared pieces: the forward operator A, the feature matrix, and the metrics.

Geometry, taken from the Zenodo record description and the Igor wave scaling
(see README, "What we inferred"):
  AFM  grid 64 x 128 over 10 x 20 um   -> 156-158 nm per pixel
  PL   grid 22 x  40 over 10 x 20 um   -> 455 nm (y) and 500 nm (x) per pixel
The PL pixel is therefore about 3.1 AFM pixels wide.

A = (optical PSF blur at AFM resolution) then (area average over the PL pixel
footprint). A is linear, so every model below is a linear map from AFM features
to the PL grid and the PSF constraint is exact, not approximate.
"""
import os

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")

NY, NX = 64, 128          # AFM grid
PY, PX = 22, 40           # PL grid
FOV_Y_UM, FOV_X_UM = 10.0, 20.0
AFM_PX_NM = FOV_X_UM * 1000.0 / NX        # 156.25 nm
PL_PX_X_NM = FOV_X_UM * 1000.0 / PX       # 500 nm
PL_PX_Y_NM = FOV_Y_UM * 1000.0 / PY       # 454.5 nm

# Assumed optical PSF. Emission is 640 nm (the Zenodo file names say so); the
# objective NA is not stated anywhere we could open, so the FWHM is an
# assumption and every result is swept over it.
PSF_FWHM_NM_DEFAULT = 450.0


def psf_sigma_px(fwhm_nm):
    return fwhm_nm / 2.3548 / AFM_PX_NM


def build_A(fwhm_nm=PSF_FWHM_NM_DEFAULT, dy=0.0, dx=0.0):
    """Dense forward operator, shape (PY*PX, NY*NX). Rows sum to 1.

    dy, dx shift the PL sampling grid, in PL pixels, for the registration search.
    """
    sig = psf_sigma_px(fwhm_nm)
    fy, fx = NY / PY, NX / PX          # AFM pixels per PL pixel
    yy = np.arange(NY)[:, None]
    xx = np.arange(NX)[None, :]
    A = np.empty((PY * PX, NY * NX), dtype=np.float64)
    for p in range(PY):
        y0, y1 = (p + dy) * fy, (p + 1 + dy) * fy
        wy = np.clip(np.minimum(yy + 1, y1) - np.maximum(yy, y0), 0, None)
        for q in range(PX):
            x0, x1 = (q + dx) * fx, (q + 1 + dx) * fx
            wx = np.clip(np.minimum(xx + 1, x1) - np.maximum(xx, x0), 0, None)
            box = wy * wx
            s = box.sum()
            if s <= 0:
                A[p * PX + q] = 0.0
                continue
            k = gaussian_filter(box / s, sig, mode="nearest")
            A[p * PX + q] = (k / k.sum()).ravel()
    return A


def load_features(standardise=True, drop=()):
    d = np.load(os.path.join(RES, "features.npz"))
    names = [str(s) for s in d["names"]]
    X = d["X"]
    keep = [i for i, n in enumerate(names) if n not in drop]
    names = [names[i] for i in keep]
    X = X[:, :, keep]
    F = X.reshape(-1, X.shape[2])
    if standardise:
        F = (F - F.mean(0)) / (F.std(0) + 1e-30)
    F = np.hstack([np.ones((F.shape[0], 1)), F])       # intercept first
    return F, ["intercept"] + names


def r2(truth, pred):
    truth = np.asarray(truth, float).ravel()
    pred = np.asarray(pred, float).ravel()
    ss = ((truth - truth.mean()) ** 2).sum()
    return 1.0 - ((truth - pred) ** 2).sum() / ss


def rmse(truth, pred):
    return float(np.sqrt(np.mean((np.asarray(truth, float).ravel()
                                  - np.asarray(pred, float).ravel()) ** 2)))


def ridge_fit(M, y, lam):
    """Least squares with ridge on every column but the intercept."""
    n, k = M.shape
    P = np.eye(k) * lam
    P[0, 0] = 0.0
    return np.linalg.solve(M.T @ M + P, M.T @ y)


def hr_gradient_penalty(F):
    """F' (Lx'Lx + Ly'Ly) F, the roughness of the AFM-resolution map as a
    quadratic form in the weights. Lets us damp the part of the solution the
    microscope cannot see without touching the part it can."""
    k = F.shape[1]
    G = np.zeros((k, k))
    for ax in (0, 1):
        D = np.diff(F.reshape(NY, NX, k), axis=ax).reshape(-1, k)
        G += D.T @ D
    return G / (NY * NX)


def ridge_fit_hr(M, y, lam, mu=0.0, G=None):
    """Ridge on the weights plus, optionally, a roughness penalty on the map."""
    k = M.shape[1]
    P = np.eye(k) * lam
    P[0, 0] = 0.0
    if mu and G is not None:
        P = P + mu * G
    return np.linalg.solve(M.T @ M + P, M.T @ y)


def psf_consistency(A, hr, pl):
    """Relative residual ||A hr - pl|| / ||pl - mean(pl)||: the hard PSF check."""
    res = A @ np.asarray(hr, float).ravel() - np.asarray(pl, float).ravel()
    return float(np.linalg.norm(res) / np.linalg.norm(pl - np.mean(pl)))
