"""Calibrated pose uncertainty from the curvature of the 3D objective (Laplace approximation).

At a fitted pose the final 3D objective J (patch NCC + NGF, z-scored with the fit's own stored
calibration, overhang at the fit's weight) is evaluated on a small grid of perturbations of the
7 pose parameters (3 rotations, 3 shifts, scale). A quadratic fit gives the Hessian H; treating
exp(J / T) as a likelihood gives a Gaussian over the parameters with covariance T (-H)^-1. That
is pushed through to the 8 box corners by sampling: the predicted 90th-percentile worst-corner
displacement (nm) is the error bar of the placement.

T is not guessed: it is calibrated on the standard benchmark (true error known) so that the 90%
error bar covers the true error of 90% of the placed synthetic tomograms, then tested on the
harder benchmark and the real data. Label rule under test: "reliable" stays reliable only if the
90% error bar is at most 4 nm (one medium voxel). Like the learned check it can only demote.

A Hessian that is not negative definite (a flat or saddle-shaped optimum) gives an unbounded
error bar along that direction; it is reported as such (infinite), which demotes.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

from hackathon_alignment.align import _score, bandpass, box_corners, downsample, rotation_zyx, standardize
from hackathon_alignment.depth_ideas import patch_grid

TOL_NM = 4.0
# finite-difference steps: rotations (deg), shifts (template / medium voxels), scale (%)
STEPS = np.array([0.3, 0.3, 0.3, 0.5, 0.5, 0.5, 0.4])
NAMES = ["rz", "ry", "rx", "dz", "dy", "dx", "scale"]


def _pose(A0: NDArray, t0: NDArray, x: NDArray) -> tuple[NDArray, NDArray]:
    A = np.exp(x[6] / 100.0) * rotation_zyx(x[0], x[1], x[2]) @ A0
    return A, t0 + x[3:6]


def setup(medium: NDArray, high: NDArray, matrix, scale_zyx, smoothing: float = 1.0, highpass_sigma: float = 10.0):
    """Template, cropped medium and the fitted pose in the frame _score uses."""
    scale = np.broadcast_to(np.asarray(scale_zyx, float), (3,))
    tm = standardize(bandpass(downsample(high, scale), smoothing, highpass_sigma))
    c = (np.asarray(tm.shape, float) - 1) / 2
    M = np.asarray(matrix, float)
    A0 = M[:3, :3] @ np.diag(1.0 / scale)
    centre = A0 @ c + M[:3, 3]
    half = int(np.ceil(np.hypot(*tm.shape[1:]) / 2)) + 8
    y0, x0 = (max(0, int(round(v)) - half) for v in centre[1:])
    y1, x1 = (min(n, int(round(v)) + half + 1) for v, n in zip(centre[1:], medium.shape[1:]))
    vol = standardize(bandpass(np.asarray(medium[:, y0:y1, x0:x1], np.float32), smoothing, highpass_sigma))
    t0 = centre - np.array([0.0, y0, x0])
    return {"tm": tm, "c": c, "vol": vol, "A0": A0, "t0": t0, "grid": patch_grid(tm)}


def objective(S: dict, x: NDArray, obj, pad: float) -> float:
    A, t = _pose(S["A0"], S["t0"], x)
    return _score(S["vol"], S["tm"], A, t, S["c"], obj=tuple(obj), pad=pad, ext={"patch": S["grid"]})


def hessian(S: dict, obj, pad: float, steps: NDArray = STEPS) -> tuple[NDArray, float, NDArray]:
    """Central-difference Hessian of J in step units (1 + 2n + 2n(n-1) evaluations) and gradient."""
    n = len(steps)
    f0 = objective(S, np.zeros(n), obj, pad)
    E = np.eye(n)
    fp = np.array([objective(S, steps * E[i], obj, pad) for i in range(n)])
    fm = np.array([objective(S, -steps * E[i], obj, pad) for i in range(n)])
    H = np.diag(fp - 2 * f0 + fm)
    g = (fp - fm) / 2
    for i, j in itertools.combinations(range(n), 2):
        e = steps * (E[i] + E[j])
        d = steps * (E[i] - E[j])
        fpp, fmm = objective(S, e, obj, pad), objective(S, -e, obj, pad)
        fpm, fmp = objective(S, d, obj, pad), objective(S, -d, obj, pad)
        H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / 4
    return H, f0, g


def corner_error_p90(S: dict, H: NDArray, T: float, voxel_nm: float, steps: NDArray = STEPS,
                     n_samples: int = 4000, seed: int = 0) -> float:
    """90th percentile of the worst-corner displacement (nm) under N(0, T (-H)^-1) in step units."""
    w, V = np.linalg.eigh(-H)
    if np.any(w <= 1e-9):
        return float("inf")
    cov = T * (V / w) @ V.T
    rng = np.random.default_rng(seed)
    X = rng.multivariate_normal(np.zeros(len(w)), cov, size=n_samples) * steps
    q = box_corners(S["tm"].shape) - S["c"]
    p0 = q @ S["A0"].T + S["t0"]
    worst = np.empty(n_samples)
    for k, x in enumerate(X):
        A, t = _pose(S["A0"], S["t0"], x)
        worst[k] = np.linalg.norm(q @ A.T + t - p0, axis=1).max()
    return float(np.percentile(worst, 90) * voxel_nm)


def apply_uncertainty_check(label: str, p90_nm: float, tol_nm: float = TOL_NM) -> str:
    if label != "reliable":
        return label
    return "reliable" if np.isfinite(p90_nm) and p90_nm <= tol_nm else "uncertain"
