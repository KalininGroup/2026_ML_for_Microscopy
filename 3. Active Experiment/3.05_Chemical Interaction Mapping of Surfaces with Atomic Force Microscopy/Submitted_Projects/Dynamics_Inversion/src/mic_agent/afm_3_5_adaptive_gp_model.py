# SPDX-License-Identifier: MIT
"""Exact-Cholesky additive linear-operator GP for ``physics_gp_adaptive_z`` (Challenge 3.5, S2).

Latent potential (eV, far-zero gauge at exactly ``Z_FAR_A = 29.0`` A for every query)::

    U(x, y, z) = sum_c theta_c(x, y) e_c(z),    c = 0 .. D-1, D = 2 + J

* ``e_0 = b(z)  = 1/(29+delta) - 1/(z+delta)``            bulk p = 1 vdW shape, theta_0 = C(x,y) = c0 + cx tx + cy ty
* ``e_1 = d(z)  = delta * db/ddelta``                     linearised log-delta direction, theta_1 = C_hat(x,y) beta_d
* ``e_j = psi_j(z) = (exp(-z/l_j) - exp(-29/l_j)) / n_j``  short-range dictionary, l_j = lambda * ratio_j, n_j its
  RMS over the public evaluation range [0.1, 29] A (tau is the RMS prior amplitude of each basis)
  with ``theta_j = g_j(x, y) ~ GP(0, tau_j^2 (kappa0 + Matern52(|dxy|; l_xy)))``; the ``kappa0`` part is the
  shared (site-independent) mean trend with profiled decay ``lambda``, the Matern part the flexible residual.

Every feature is exactly zero at z = 29, so the predicted mean and both predicted SDs vanish exactly there.
U_apex = the psi part, U_bulk = the b and d parts.

An observation is any linear functional ``y_i = sum_c O_ic theta_c(s_i) + eps_i`` of one site. For a frequency
shift ``O_ic = (M e_c)(z_i)`` with the exact 32-node Gauss-Chebyshev finite-amplitude operator applied to the
analytic force ``-e_c'(z)`` (same quadrature and calibration as ``afm_3_5_baseline.build_fm_matrix``). Virtual
curvature observations use ``O_ic = e_c''(z_i)``.

Posterior (explicit-basis GP, Rasmussen & Williams 2006 sec. 2.7, prior beta ~ N(0, B)), with a *cut*: the bulk
coefficients ``beta = (c0, cx, cy, beta_d)`` are estimated only from observations flagged ``bulk_ok`` (unique-XY
sites with >= 2 settled z >= 8 A points); every observation conditions the short-range fields::

    Ky = Kg + diag(noise);  A_E = B^-1 + H_E Ky_EE^-1 H_E^T;  beta = A_E^-1 H_E Ky_EE^-1 y_E;  V_beta = A_E^-1
    mean theta(q) = Phi(q) beta + Kq Ky^-1 (y - H^T beta)
    cov  theta(q, s) = Gamma(q, s) - Kq Ky^-1 Ks^T + R(q) V_beta R(s)^T,   R(q) = Phi(q) - Kq Ky^-1 H^T

so bulk-parameter uncertainty, its cross terms with the short-range fields and the GP residual all propagate to
``sigma_total_ev`` and ``sigma_apex_ev``. With all observations in E this is the standard joint posterior.
No training, no learned weights: analytical conditioning only.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from mic_agent.afm_3_5_baseline import (
    A_TO_M,
    COPC_AMPLITUDE_PM,
    COPC_F0_HZ,
    COPC_K_N_PER_M,
    EV_PER_A_TO_N,
    INTERIOR_XY_BOUNDS_A,
    PM_TO_A,
)

Z_FAR_A = 29.0
N_QUAD = 32
AMP_A = COPC_AMPLITUDE_PM * PM_TO_A
UQ = np.cos((np.arange(N_QUAD) + 0.5) * np.pi / N_QUAD)
# df = OP_COEF * mean_q(F(z + A u_q) u_q), F in eV/A (identical to build_fm_matrix / forward_df_from_force)
OP_COEF = -COPC_F0_HZ * EV_PER_A_TO_N / (COPC_K_N_PER_M * AMP_A * A_TO_M)
EV_PER_A2_TO_N_PER_M = EV_PER_A_TO_N / A_TO_M  # 16.0218 N/m per eV/A^2
K_EV_PER_A2 = COPC_K_N_PER_M / EV_PER_A2_TO_N_PER_M  # static Giessibl bound in eV/A^2
XY_CENTER = 0.5 * (INTERIOR_XY_BOUNDS_A[0] + INTERIOR_XY_BOUNDS_A[1])
XY_HALF = 0.5 * (INTERIOR_XY_BOUNDS_A[1] - INTERIOR_XY_BOUNDS_A[0])
N_BETA = 4
LOG2PI = math.log(2.0 * math.pi)


class Features:
    """z-features e_c(z) (eV per unit theta), derivatives and the exact finite-amplitude df operator."""

    def __init__(self, delta: float, lam: float, ratios: Sequence[float]) -> None:
        if not (delta > AMP_A and lam > 0.0):
            raise ValueError("delta must exceed the oscillation amplitude and lambda must be positive")
        self.delta = float(delta)
        self.lam = float(lam)
        self.ells = np.array([lam * float(r) for r in ratios], dtype=float)
        # each basis is divided by its RMS over the public evaluation range [0.1, 29] A (the range NRMSE
        # integrates), so tau is the RMS prior amplitude of every basis in that metric
        zg = np.linspace(0.1, Z_FAR_A, 2001)
        raw = np.exp(-zg[:, None] / self.ells) - np.exp(-Z_FAR_A / self.ells)
        self.norm = np.sqrt(np.mean(raw ** 2, axis=0))
        self.D = 2 + len(self.ells)

    def _parts(self, z: np.ndarray, order: int) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        d = self.delta
        s = z + d
        sf = Z_FAR_A + d
        out = np.empty(z.shape + (self.D,), dtype=float)
        ex = np.exp(-z[..., None] / self.ells) / self.norm
        if order == 0:
            out[..., 0] = 1.0 / sf - 1.0 / s
            out[..., 1] = d * (1.0 / (s * s) - 1.0 / (sf * sf))
            out[..., 2:] = ex - np.exp(-Z_FAR_A / self.ells) / self.norm
        elif order == 1:
            out[..., 0] = 1.0 / (s * s)
            out[..., 1] = -2.0 * d / s ** 3
            out[..., 2:] = -ex / self.ells
        else:
            out[..., 0] = -2.0 / s ** 3
            out[..., 1] = 6.0 * d / s ** 4
            out[..., 2:] = ex / self.ells ** 2
        return out

    def pot(self, z: np.ndarray) -> np.ndarray:
        return self._parts(z, 0)

    def d1(self, z: np.ndarray) -> np.ndarray:
        return self._parts(z, 1)

    def d2(self, z: np.ndarray) -> np.ndarray:
        return self._parts(z, 2)

    def op(self, z: np.ndarray) -> np.ndarray:
        """(M e_c)(z) in Hz per unit theta: 32-node Gauss-Chebyshev average of the force -e_c'."""
        z = np.asarray(z, dtype=float)
        zz = z[..., None] + AMP_A * UQ
        force = -self.d1(zz)  # (..., Nq, D)
        return OP_COEF * np.mean(force * UQ[:, None], axis=-2)


def matern52(a: np.ndarray, b: np.ndarray, ell: float) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 2)
    b = np.asarray(b, dtype=float).reshape(-1, 2)
    r = np.sqrt((a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2)
    s = math.sqrt(5.0) * r / ell
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def phi_matrix(xy: np.ndarray, D: int, c_hat: np.ndarray | None) -> np.ndarray:
    """Phi(q): (Q, D, 4) map from beta = (c0, cx, cy, beta_d) to theta(q)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    tx = (xy[:, 0] - XY_CENTER) / XY_HALF
    ty = (xy[:, 1] - XY_CENTER) / XY_HALF
    out = np.zeros((len(xy), D, N_BETA), dtype=float)
    out[:, 0, 0] = 1.0
    out[:, 0, 1] = tx
    out[:, 0, 2] = ty
    if c_hat is not None:
        out[:, 1, 3] = c_hat[0] + c_hat[1] * tx + c_hat[2] * ty
    return out


def _chol(K: np.ndarray) -> np.ndarray:
    """Cholesky with a per-row relative jitter (never adds a large absolute nugget to small-variance rows)."""
    dg = np.abs(np.diag(K)).copy()
    eps = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(K + np.diag(eps * dg))
        except np.linalg.LinAlgError:
            eps = 1e-12 if eps == 0.0 else eps * 100.0
    raise np.linalg.LinAlgError("covariance not positive definite after jitter")


class OperatorGP:
    """Exact posterior over theta(x, y) given N <= ~300 linear observations (see module docstring)."""

    def __init__(self, sites: np.ndarray, site_idx: np.ndarray, O: np.ndarray, y: np.ndarray,
                 noise_var: np.ndarray, bulk_ok: np.ndarray, *, tau: np.ndarray, lxy: float, kappa0: float,
                 b_diag: np.ndarray, c_hat: np.ndarray | None) -> None:
        self.sites = np.asarray(sites, dtype=float).reshape(-1, 2)
        self.site_idx = np.asarray(site_idx, dtype=int)
        self.O = np.asarray(O, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.nv = np.asarray(noise_var, dtype=float)
        self.E = np.asarray(bulk_ok, dtype=bool)
        self.D = self.O.shape[1] if self.O.ndim == 2 and self.O.size else len(tau)
        self.tau2 = np.asarray(tau, dtype=float) ** 2  # (D,), zero for bulk rows
        self.lxy = float(lxy)
        self.kappa0 = float(kappa0)
        self.B = np.asarray(b_diag, dtype=float)
        self.c_hat = None if c_hat is None else np.asarray(c_hat, dtype=float)
        n = len(self.y)
        self.n = n
        if not (np.all(np.isfinite(self.y)) and np.all(np.isfinite(self.O)) and np.all(self.nv > 0)):
            raise ValueError("observations, operator rows and noise variances must be finite (noise > 0)")
        if n == 0:
            self.beta = np.zeros(N_BETA)
            self.Vbeta = np.diag(self.B)
            return
        Ps = phi_matrix(self.sites, self.D, self.c_hat)[self.site_idx]  # (N, D, p)
        self.H = np.einsum("nd,ndp->pn", self.O, Ps)
        G = self.kappa0 + matern52(self.sites, self.sites, self.lxy)
        Kg = G[np.ix_(self.site_idx, self.site_idx)] * ((self.O * self.tau2) @ self.O.T)
        self.Ky = Kg + np.diag(self.nv)
        self.L = _chol(self.Ky)
        Binv = np.diag(1.0 / self.B)
        e = np.flatnonzero(self.E)
        if e.size:
            Le = _chol(self.Ky[np.ix_(e, e)])
            He = self.H[:, e]
            KiH = cho_solve((Le, True), He.T)
            A = Binv + He @ KiH
            self.beta = np.linalg.solve(A, KiH.T @ self.y[e])
            self.Vbeta = np.linalg.inv(A)
            self.Vbeta = 0.5 * (self.Vbeta + self.Vbeta.T)
        else:
            self.beta = np.zeros(N_BETA)
            self.Vbeta = np.diag(self.B)
        self.a = cho_solve((self.L, True), self.y - self.H.T @ self.beta)
        self.ZH = solve_triangular(self.L, self.H.T, lower=True)  # (N, p)

    # -------------------------------------------------------------- evidence
    def log_ml(self) -> float:
        """Joint log marginal likelihood of all observations with beta integrated (Rasmussen eq. 2.43)."""
        if self.n == 0:
            return 0.0
        Binv = np.diag(1.0 / self.B)
        Kiy = cho_solve((self.L, True), self.y)
        b = self.H @ Kiy
        A = Binv + self.H @ cho_solve((self.L, True), self.H.T)
        La = _chol(A)
        quad = -0.5 * float(self.y @ Kiy) + 0.5 * float(b @ cho_solve((La, True), b))
        logdet = (np.sum(np.log(np.diag(self.L))) + np.sum(np.log(np.diag(La)))
                  + 0.5 * float(np.sum(np.log(self.B))))
        return float(quad - logdet - 0.5 * self.n * LOG2PI)

    # -------------------------------------------------------------- posterior
    def _kq(self, xy: np.ndarray) -> np.ndarray:
        """Cov(theta(q), y): (Q, D, N)."""
        G = self.kappa0 + matern52(xy, self.sites, self.lxy)[:, self.site_idx]  # (Q, N)
        return G[:, None, :] * (self.O.T * self.tau2[:, None])[None, :, :]

    def _parts(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        Q = len(xy)
        Phi = phi_matrix(xy, self.D, self.c_hat)
        if self.n == 0:
            return Phi, np.zeros((Q, self.D)), np.zeros((0, Q, self.D)), Phi
        Kq = self._kq(xy)
        W = solve_triangular(self.L, Kq.reshape(Q * self.D, self.n).T, lower=True).reshape(self.n, Q, self.D)
        mean_gp = np.einsum("qdn,n->qd", Kq, self.a)
        R = Phi - np.einsum("nqd,np->qdp", W, self.ZH)
        return Phi, mean_gp, W, R

    def posterior(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean (Q, D) and covariance (Q, D, D) of theta at XY points."""
        Phi, mean_gp, W, R = self._parts(xy)
        mean = Phi @ self.beta + mean_gp
        cov = np.einsum("qdp,pr,qer->qde", R, self.Vbeta, R)
        if W.shape[0]:
            cov -= np.matmul(W.transpose(1, 2, 0), W.transpose(1, 0, 2))
        cov += np.diag(self.tau2 * (self.kappa0 + 1.0))[None, :, :]
        return mean, 0.5 * (cov + np.transpose(cov, (0, 2, 1)))

    def cross(self, xy_q: np.ndarray, xy_s: np.ndarray) -> np.ndarray:
        """Posterior cross-covariance Cov(theta(q), theta(s)): (Q, S, D, D)."""
        _, _, Wq, Rq = self._parts(xy_q)
        _, _, Ws, Rs = self._parts(xy_s)
        G = self.kappa0 + matern52(xy_q, xy_s, self.lxy)  # (Q, S)
        out = G[:, :, None, None] * np.diag(self.tau2)[None, None]
        out = out + np.einsum("qdp,pr,ser->qsde", Rq, self.Vbeta, Rs)
        if Wq.shape[0]:
            Q, S, D = Wq.shape[1], Ws.shape[1], self.D
            WW = Wq.reshape(self.n, Q * D).T @ Ws.reshape(self.n, S * D)  # BLAS
            out -= WW.reshape(Q, D, S, D).transpose(0, 2, 1, 3)
        return out


__all__ = ["Features", "OperatorGP", "matern52", "phi_matrix", "OP_COEF", "K_EV_PER_A2", "Z_FAR_A", "N_BETA"]
