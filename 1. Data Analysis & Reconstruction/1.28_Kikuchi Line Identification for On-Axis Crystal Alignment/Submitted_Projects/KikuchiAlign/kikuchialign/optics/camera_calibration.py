"""Camera orientation and scale from patterns at known stage tilts. Forward models: they predict the DISPLACEMENT from the
tilts, because the displacement carries the noise and the tilt does not.

    1 "scaled orthogonal"  d = s Rot(phi) F (Y - Y0)                     linear, small angles       4 parameters
    2 "affine"             d = J Y + d0                                   linear, no physics         6 parameters
    3 "physical"           d = camera.pixels( R(alpha, beta) g )          nested rotations, projection law   5 parameters
                           g = R(alpha0, beta0)^T z; unknown phi, s, alpha0, beta0 and the mirror as a discrete choice

Displacements are in degrees on the detector (small-angle equivalent of the nominal scale), right and UP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from kikuchialign.mechanics.coordinate_frames import Z
from kikuchialign.mechanics.rotation_model import StageRotation

from .detector_projection import Camera


@dataclass
class CalibrationResult:
    model: str
    mirrored: bool | None
    params: dict
    sigma: dict                    # 1 s.d. from the Jacobian and the residual scatter; inf = not determined
    residuals: np.ndarray          # px, (n, 2)
    rss: float
    n_par: int
    rank: int
    singular_values: np.ndarray    # of the column-scaled Jacobian
    condition: float
    loo: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    aicc: float = float("nan")

    @property
    def rms_px(self) -> float:
        return float(np.sqrt(np.mean(np.sum(self.residuals ** 2, 1))))


def _names(model):
    return {"scaled orthogonal": ["phi", "scale", "alpha0", "beta0"], "affine": ["Jxa", "Jxb", "Jya", "Jyb", "x0", "y0"],
            "physical": ["phi", "scale", "alpha0", "beta0"]}[model]


def predict(model, mirrored, x, Y, cam: Camera, stage: StageRotation) -> np.ndarray:
    """Displacement in px for tilts Y (rad, shape (n, 2))."""
    if model == "affine":
        return (Y @ np.array([[x[0], x[1]], [x[2], x[3]]]).T + [x[4], x[5]]) / (cam.wavelength * cam.per_px)
    phi, s, a0, b0 = x
    c = cam.with_(rotation=phi, mirrored=bool(mirrored), scale=s)
    if model == "physical":
        g = stage.R(a0, b0).T @ Z
        return c.pixels(stage.directions(Y, g))
    m = Y - [a0, b0]                                         # small angles: n = (beta', -alpha', 1)
    return np.stack([m[:, 1], -m[:, 0]], 1) @ np.linalg.inv(c.C).T / (cam.wavelength * cam.per_px)


def _closed_form(d, Y, mirrored, scale_fixed=None):
    """Least-squares rotation and scale for small angles: (beta - beta0, -(alpha - alpha0)) = C d. Start of the full fit."""
    X, T = d * [1, -1 if mirrored else 1], np.stack([Y[:, 1], -Y[:, 0]], 1)
    x, t = X - X.mean(0), T - T.mean(0)
    n = max(np.sum(x * x), 1e-30)
    p, q = np.sum(x * t) / n, np.sum(x[:, 0] * t[:, 1] - x[:, 1] * t[:, 0]) / n
    phi, s = np.arctan2(q, p), float(np.clip(scale_fixed or np.hypot(p, q), 0.31, 2.9))
    m = s * np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]) @ X.mean(0)
    return np.array([phi, s, Y[:, 0].mean() + m[1], Y[:, 1].mean() - m[0]])


def fit(model, d_px, Y, cam: Camera, stage=StageRotation(), mirrored=False, scale_fixed: float | None = None, w=None, with_loo=True) -> CalibrationResult:
    d, Y = np.asarray(d_px, float), np.asarray(Y, float)
    w = np.ones(len(d)) if w is None else np.asarray(w, float)
    names = _names(model)
    free = np.array([not (n == "scale" and scale_fixed) for n in names])

    def full(v):
        x = np.empty(len(names)); x[free] = v
        if not free.all():
            x[~free] = scale_fixed
        return x

    def run(d, Y, w, starts):
        f = lambda v: ((predict(model, mirrored, full(v), Y, cam, stage) - d) * w[:, None]).ravel()
        if model == "affine":
            return least_squares(f, starts[0], method="lm")
        lo = np.array([-np.inf, 0.3, -np.pi / 2, -np.pi / 2])[free]
        hi = np.array([np.inf, 3.0, np.pi / 2, np.pi / 2])[free]
        return min((least_squares(f, np.asarray(s)[free], bounds=(lo, hi), x_scale=0.1, xtol=1e-12, ftol=1e-12) for s in starts), key=lambda r: r.cost)

    if model == "affine":
        starts = [np.array([0.5, 0.5, 0.5, -0.5, 0, 0.0])]
    else:
        starts = [_closed_form(d * cam.wavelength * cam.per_px, Y, mirrored, scale_fixed)]
    r = run(d, Y, w, starts)
    x = full(r.x)
    J = r.jac
    sc = np.linalg.norm(J, axis=0)
    U, sv, Vt = np.linalg.svd(J / np.where(sc > 0, sc, 1), full_matrices=False)
    rank = int(np.sum(sv > 1e-6 * sv[0]))
    n, k = d.size, int(free.sum())
    rss = 2 * r.cost
    var = rss / max(n - rank, 1)
    sig = np.full(k, np.inf)
    inv2 = np.where(sv > 1e-6 * sv[0], 1 / np.maximum(sv, 1e-300) ** 2, 0)
    cov = (Vt.T * inv2) @ Vt / np.outer(np.where(sc > 0, sc, 1), np.where(sc > 0, sc, 1)) * var
    null = Vt[sv <= 1e-6 * sv[0]]
    det = np.ones(k, bool) if not len(null) else np.abs(null).max(0) < 1e-4       # takes no part in an undetermined combination
    det &= sc > 0
    sig[det] = np.sqrt(np.diag(cov)[det])
    s_all = np.zeros(len(names)); s_all[free] = sig
    res = CalibrationResult(model, mirrored if model != "affine" else None, dict(zip(names, x)), dict(zip(names, s_all)),
                            d - predict(model, mirrored, x, Y, cam, stage), rss, k, rank, sv, float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"))
    res.aicc = n * np.log(max(rss, 1e-12) / n) + 2 * (k + 1) + (2 * (k + 1) * (k + 2) / (n - k - 2) if n - k - 2 > 0 else np.inf)
    if with_loo and len(d) > (k + 1) // 2 + 1:
        out = np.empty_like(d)
        for i in range(len(d)):
            m = np.arange(len(d)) != i
            q = run(d[m], Y[m], w[m], [x])
            out[i] = d[i] - predict(model, mirrored, full(q.x), Y[i:i + 1], cam, stage)[0]
        res.loo = out
    return res


def design_report(Y_deg) -> dict:
    """Can a set of tilts determine the camera at all? Spread of the tilts in their best and worst direction, degrees."""
    Y = np.asarray(Y_deg, float)
    s = np.linalg.svd(Y - Y.mean(0), compute_uv=False) / np.sqrt(len(Y))
    return {"images": len(Y), "spread_best": float(s[0]), "spread_worst": float(s[-1]), "both_axes": bool(s[-1] > 0.5)}
