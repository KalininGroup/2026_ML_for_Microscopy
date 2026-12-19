import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import j1

N_PHI = 8                     # direction sectors (0, 22.5, ... 157.5 deg)


def polar_spectrum(im, kmin=0.02, kmax=0.35, n_k=14, n_phi=N_PHI):
    im = np.asarray(im, float)
    im = (im - im.mean()) / max(im.mean(), 1.0)
    h, w = im.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    F = np.abs(np.fft.fft2(im * win)) ** 2 / (win ** 2).sum()
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k = np.hypot(kx, ky)
    ph = np.arctan2(ky, kx) % math.pi
    N = float(F[k > 0.42].mean())
    ke = np.geomspace(kmin, kmax, n_k + 1)
    ik = np.digitize(k, ke) - 1
    ip = np.floor((ph + math.pi / n_phi / 2) / (math.pi / n_phi)).astype(int) % n_phi
    ok = (ik >= 0) & (ik < n_k)
    idx = ik[ok] * n_phi + ip[ok]
    s = np.bincount(idx, F[ok], n_k * n_phi).reshape(n_k, n_phi)
    m = np.bincount(idx, None, n_k * n_phi).reshape(n_k, n_phi)
    P = s / np.maximum(m, 1)
    kc = np.sqrt(ke[1:] * ke[:-1])
    return P - N, N, kc, np.arange(n_phi) * math.pi / n_phi, m / 2.0     # m/2: F(k) = F(-k)


def jinc(x):
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-6
    out[nz] = 2 * j1(x[nz]) / x[nz]
    return out


def otf2(k_m, phi, z, ax, ay, alpha, s0):
    """|H|^2 on the (k, phi) grid. k_m: spatial frequency in 1/m (nk,), phi (nphi,), z, ax, ay, s0 in m."""
    a = ax * np.cos(2 * phi) + ay * np.sin(2 * phi)
    rho2 = alpha ** 2 * np.maximum(z * z - 2 * z * a + ax * ax + ay * ay, 0.0)
    x = 2 * math.pi * k_m[:, None] * np.sqrt(rho2)[None, :]
    return (jinc(x) * np.exp(-2 * math.pi ** 2 * s0 ** 2 * k_m[:, None] ** 2)) ** 2


class Frames:
    """Spectra of frames at known WD read-backs (m), one pixel size (m)."""

    def __init__(self, px_m, alpha):
        self.px, self.alpha = px_m, alpha
        self.w, self.P, self.N, self.M = [], [], [], None
        self.dA = []                   # known astigmatism change of each frame (m): stigmator moves are phase diversity
        self.k = self.phi = None

    def add(self, im, wd_m, dA=(0.0, 0.0)):
        P, N, kc, phi, m = polar_spectrum(im)
        self.dA.append(tuple(float(v) for v in dA))
        self.w.append(float(wd_m)); self.P.append(P); self.N.append(N)
        self.k, self.phi, self.M = kc / self.px, phi, m

    def cost(self, w0, ax, ay, s0):
        """-2 log likelihood (Gaussian approximation of the periodogram statistics) with S(k, phi) profiled out."""
        P = np.array(self.P)                                         # (n, nk, nphi)
        N = np.array(self.N)[:, None, None]
        H = np.array([otf2(self.k, self.phi, w - w0, ax + da[0], ay + da[1], self.alpha, s0)
                      for w, da in zip(self.w, self.dA)])

        V = (np.maximum(P, 0) + N) ** 2 / np.maximum(self.M, 1)[None]
        Wt = 1.0 / V
        S = np.maximum((Wt * P * H).sum(0) / np.maximum((Wt * H * H).sum(0), 1e-30), 0.0)
        r = P - S[None] * H
        return float((Wt * r * r).sum())


def fit(fr, w_guess, span, fit_astig=True, s0_px=0.6, a_max=1.0e-6, n_grid=41, a0=(0.0, 0.0)):
    s0 = s0_px * fr.px
    best = None
    for w0 in np.linspace(w_guess - span, w_guess + span, n_grid):
        c = fr.cost(w0, 0.0, 0.0, s0)
        if best is None or c < best[0]:
            best = (c, w0, 0.0, 0.0)
    if fit_astig:
        best = (fr.cost(best[1], a0[0], a0[1], s0), best[1], a0[0], a0[1])
        g = np.linspace(-a_max, a_max, 21)
        dw = span / (n_grid - 1)
        for w0 in best[1] + dw * np.array([-1.0, 0.0, 1.0]):
            for ax in a0[0] + g:
                for ay in a0[1] + g:
                    c = fr.cost(w0, ax, ay, s0)
                    if c < best[0]:
                        best = (c, w0, ax, ay)
    sc = np.array([1e-7, 1e-7, 1e-7])
    x0 = np.array(best[1:]) / sc
    if fit_astig:
        f = lambda x: fr.cost(*(x * sc), s0)
    else:
        f = lambda x: fr.cost(x[0] * sc[0], 0.0, 0.0, s0)
        x0 = x0[:1]
    r = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=0.02, fatol=1e-3, maxiter=400))
    x = r.x * sc[:len(r.x)]

    n = len(x)
    h = 0.05 * sc[:n]
    Hs = np.zeros((n, n))
    f0 = fr.cost(*(_full(x)), s0)
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            v = (fr.cost(*_full(x + ei + ej), s0) - fr.cost(*_full(x + ei - ej), s0)
                 - fr.cost(*_full(x - ei + ej), s0) + fr.cost(*_full(x - ei - ej), s0)) / (4 * h[i] * h[j])
            Hs[i, j] = Hs[j, i] = v
    try:
        cov = 2 * np.linalg.inv(Hs)
        if np.any(np.diag(cov) <= 0):
            cov = np.diag(np.full(n, np.inf))
    except np.linalg.LinAlgError:
        cov = np.diag(np.full(n, np.inf))
    return _full(x), cov, f0


def _full(x):
    x = list(x)
    return x + [0.0] * (3 - len(x))
