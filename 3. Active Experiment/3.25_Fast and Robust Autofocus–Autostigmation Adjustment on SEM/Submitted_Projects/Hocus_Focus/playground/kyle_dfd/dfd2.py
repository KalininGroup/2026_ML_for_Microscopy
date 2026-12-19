"""Training-free Fourier Focus for SEM focus + stigmation, version 2 (numpy only).

Changes from dfd.py (v1)
 1. Noise. SEM noise is NOT white: it is low-passed along the fast scan line, so its power depends on |fx| only
    (falls ~4x from fx=0 to 0.5) and is flat along fy. v1 subtracted one flat level measured at 0.42-0.5 cyc/px; the
    left-over noise looked like signal and made blurred frames look sharper. Here every frame measures its own curve
    N(fx) from its rows |fy| > 0.4.
 2. Estimator. Instead of pairwise log ratios (which need both frames above the noise), one joint fit of the beam
    model to all frames of the episode, in the power domain, with the unknown object spectrum eliminated per bin.

Model, for frame j at lattice position p_j = (z, x, y):
    P_j(f) = g_j h(f) exp(-4 pi^2 f' S_j f) + N_j(f)
    (exp is replaced by the heavier-tailed (1 + L/nu)^-nu when ERR["inu"] = 1/nu > 0)
    S_j = k^2 (d I + A)^2 ,  d = z - z0 - c . (x - xr, y - yr) ,  A = [[ac, as], [as, -ac]] ,  alpha = a0 + M (x - xr, y - yr)
Unknown: z0, k, a0 (2), M (2x2), c (2, the focus shift caused by the stigmators), gains g_j, object spectrum h(f) (>= 0, per bin). The optimum is d = 0, alpha = 0.
Gains absorb brightness / contrast changes. Nothing comes from other volumes except the broad priors in PRIOR.
"""
from __future__ import annotations

import numpy as np

from dfd import _periodic

PI2 = 4 * np.pi**2


class Bins:
    """Polar bins (ring x sector) and the per-frame noise curve N(|fx|)."""

    def __init__(self, shape=(388, 388), nr=26, na=8, fmin=0.005, fmax=0.40, dmin=0.005, fy_noise=0.40, deg=3):
        h, w = shape
        fy = np.fft.fftfreq(h)[:, None] * np.ones((1, w))
        fx = np.fft.fftfreq(w)[None, :] * np.ones((h, 1))
        r = np.hypot(fx, fy)
        g = np.geomspace(fmin, fmax, nr + 1)
        e = [fmin]
        while e[-1] < fmax - 1e-9:  # geometric rings, never thinner than dmin
            e.append(min(fmax, max(e[-1] + dmin, e[-1] * g[1] / g[0])))
        nr = len(e) - 1
        ri = np.digitize(r, e) - 1
        ai = np.floor(np.mod(np.arctan2(fy, fx) + np.pi / (2 * na), np.pi) / np.pi * na).astype(int) % na
        ok = (ri >= 0) & (ri < nr)
        idx = np.where(ok, ri * na + ai, -1).ravel()
        cnt = np.bincount(idx[idx >= 0], minlength=nr * na)
        keep = np.flatnonzero(cnt)
        lut = np.full(nr * na + 1, -1)
        lut[keep] = np.arange(len(keep))
        self.idx = np.where(idx >= 0, lut[idx], -1)
        self.sel = self.idx >= 0
        self.sidx = self.idx[self.sel]
        self.nb = len(keep)
        self.count = cnt[keep].astype(float)
        self.fxx, self.fyy, self.fxy = self._m(fx * fx), self._m(fy * fy), self._m(fx * fy)
        self.fr = np.sqrt(self.fxx + self.fyy)
        rows = np.abs(np.fft.fftfreq(h)) > fy_noise
        self.rows = rows
        self.u = np.abs(np.fft.fftfreq(w))
        self.V = np.vander(self.u**2 / 0.25, deg + 1)

    def _m(self, q):
        return np.bincount(self.sidx, np.asarray(q).ravel()[self.sel], self.nb) / self.count

    def spectrum(self, img):
        """(P, N): binned power and binned noise power of one image."""
        x = np.asarray(img, float)
        x = _periodic(x - x.mean())
        P = np.abs(np.fft.fft2(x)) ** 2 / x.size
        col = P[self.rows].mean(0)
        use = self.u > 0.02
        c, *_ = np.linalg.lstsq(self.V[use], np.log(col[use]), rcond=None)
        N = np.exp(self.V @ c)[None, :] * np.ones((x.shape[0], 1))
        return self._m(P), self._m(N)


# broad priors: (mean, sd). lnk2: k in px per focus step. M in focus steps per stig step.
PRIOR = dict(lnk2=(0.0, 2.0), m=3.0, a0=6.0, z0=8.0, lng=1.0, c=1e-4, sym=0.0)  # c ~ 0: the coupling did not help on the choosing days
ERR = dict(eps=0.02, tau=0.08, inu=0.0, floor=0.3)  # noise-curve error (fraction of N), model error (fraction of signal)


NP = 10  # number of beam parameters


class Fit:
    """Result of the joint fit. opt = (z0, x0, y0) in the units of pos; cov = its covariance."""


def _blur_opt(th, pos, ref, q):
    """As _blur, but th[2:4] is the stigmator optimum X0 itself (relative to ref): alpha = M (X - X0)."""
    X0, M = th[2:4], th[4:8].reshape(2, 2)
    t = th.copy()
    t[2:4] = -M @ X0
    L, D = _blur(t, pos, ref, q)
    D4 = D.copy()
    D4[2] = -(M[0, 0] * D[2] + M[1, 0] * D[3])
    D4[3] = -(M[0, 1] * D[2] + M[1, 1] * D[3])
    D4[4], D4[5] = D[4] - X0[0] * D[2], D[5] - X0[1] * D[2]
    D4[6], D4[7] = D[6] - X0[0] * D[3], D[7] - X0[1] * D[3]
    return L, D4


def _blur(th, pos, ref, q):
    """E-exponent L_jb = 4 pi^2 f'S_j f and its derivatives wrt th = [z0, lnk2, a0c, a0s, Mcx, Mcy, Msx, Msy, cx, cy]."""
    X = pos[:, 1:] - ref[1:]
    d = pos[:, 0] - th[0] - X @ th[8:10]
    ac = th[2] + th[4] * X[:, 0] + th[5] * X[:, 1]
    as_ = th[3] + th[6] * X[:, 0] + th[7] * X[:, 1]
    k2 = np.exp(th[1])
    ii, cc, ss = q  # 4pi^2 * (fxx+fyy), (fxx-fyy), 2fxy
    iso = d * d + ac * ac + as_ * as_
    L = k2 * (iso[:, None] * ii + (2 * d * ac)[:, None] * cc + (2 * d * as_)[:, None] * ss)
    dd = k2 * ((2 * d)[:, None] * ii + (2 * ac)[:, None] * cc + (2 * as_)[:, None] * ss)
    dac = k2 * ((2 * ac)[:, None] * ii + (2 * d)[:, None] * cc)
    das = k2 * ((2 * as_)[:, None] * ii + (2 * d)[:, None] * ss)
    D = np.stack([-dd, L, dac, das, dac * X[:, :1], dac * X[:, 1:], das * X[:, :1], das * X[:, 1:], -dd * X[:, :1], -dd * X[:, 1:]])
    return L, D


def joint_fit(pos, specs, bins: Bins, z_starts=None, th_starts=(), iters=25, prior=PRIOR, err=ERR, m_guess=None):
    """Fit the beam model to frames at pos (n x 3 lattice positions: z, x, y). Returns Fit (best of several starts)."""
    pos = np.asarray(pos, float)
    P = np.array([s[0] for s in specs])
    N = np.array([s[1] for s in specs])
    Y = P - N
    n = len(pos)
    q = (PI2 * (bins.fxx + bins.fyy), PI2 * (bins.fxx - bins.fyy), PI2 * 2 * bins.fxy)
    cnt = bins.count / 2  # the PSD of a real image is even
    ref = pos[0].copy()
    zc = pos[:, 0].mean()
    mu = np.zeros(NP)
    mu[:2] = zc, prior["lnk2"][0]
    sd = np.array([prior["z0"], prior["lnk2"][1], prior["a0"], prior["a0"]] + [prior["m"]] * 4 + [prior["c"]] * 2)
    K = np.diag(1 / sd**2)
    if prior["sym"] > 0:  # two equal quadrupoles 45 deg apart: M = [[-m, b], [b, m]] up to sd `sym`
        for a, b, sg in ((4, 7, 1), (5, 6, -1)):
            v = np.zeros(NP)
            v[a], v[b] = 1, sg
            K += np.outer(v, v) / prior["sym"] ** 2
    starts = [np.array(t, float) for t in th_starts]
    if z_starts is None:
        lo, hi = pos[:, 0].min(), pos[:, 0].max()
        z_starts = np.unique([lo - 3, lo, zc, hi, hi + 3]) if not starts else []
    for z in z_starts:
        t = mu.copy()
        t[0] = z
        t[2:4] = 0.05
        starts.append(t)
    res = sorted((_lm(t0, pos, ref, Y, N, q, cnt, mu, K, prior["lng"], err, iters) for t0 in starts), key=lambda r: r[0])
    best = res[0]
    cost, th, lng, H, chi = best
    f = Fit()
    f.tried = []  # distinct local minima, best first
    for r in res:
        if all(np.abs(r[1][:2] - t[:2]).max() > 0.1 for t in f.tried):
            f.tried.append(r[1])
    f.th, f.cost, f.lng, f.chi, f.ref, f.n = th, cost, lng, chi, ref, n
    C = np.linalg.inv(H + 1e-9 * np.eye(len(H)))[:NP, :NP] * max(1.0, chi)
    f.k = float(np.exp(th[1] / 2))
    f.M = th[4:8].reshape(2, 2)
    f.cov_th = C
    # stig optimum: minimise |a0 + M X|^2 + ridge (ridge = unknown-M guard)
    MM = f.M.T @ f.M + 1e-4 * np.eye(2)
    X0 = -np.linalg.solve(MM, f.M.T @ th[2:4])
    f.opt = np.array([th[0] + th[8:10] @ X0, ref[1] + X0[0], ref[2] + X0[1]])
    # delta method: X0 = -M^-1 a0  ->  dX0 = -M^-1 (da0 + dM X0)
    J = np.zeros((3, NP))
    J[0, 0] = 1
    J[0, 8:10] = X0
    Mi = np.linalg.solve(MM, f.M.T)
    J[1:, 2:4] = -Mi
    J[1:, 4:6] = -Mi[:, :1] * X0[None, :]
    J[1:, 6:8] = -Mi[:, 1:] * X0[None, :]
    J[0] += th[8:10] @ J[1:]
    f.cov = J @ C @ J.T
    f.sd = np.sqrt(np.clip(np.diag(f.cov), 0, None))
    return f


def _model(th, lng, pos, ref, Y, N, q, cnt, err):
    L, D = (_blur_opt if err.get("opt") else _blur)(th, pos, ref, q)
    a = err["inu"]
    if a > 0:
        E = -np.log1p(a * L) / a
        D = D / (1 + a * L)
    else:
        E = -L
    G = np.exp(np.clip(lng[:, None] + E - E.max(0), -60, 20))  # max over frames moved into h
    return L, D, G


def _profile(G, Y, N, cnt, err, S0):
    """Object spectrum per bin (>=0) and weights; S0 = current signal estimate used for the variance."""
    var = (2 * S0 * N + N * N) / cnt + (err["eps"] * N) ** 2 + (err["tau"] * S0) ** 2 + (err["floor"] / cnt) * S0**2
    W = 1 / var
    h = np.clip((W * Y * G).sum(0) / np.maximum((W * G * G).sum(0), 1e-300), 0, None)
    return W, h


def _obj(th, lng, pos, ref, Y, N, q, cnt, mu, K, sg, err, S0):
    L, D, G = _model(th, lng, pos, ref, Y, N, q, cnt, err)
    W, h = _profile(G, Y, N, cnt, err, S0)
    S = h * G
    R = (Y - S) * np.sqrt(W)
    # Student-like robust cost
    c2 = 9.0
    rho = c2 * np.log1p(R * R / c2)
    return rho.sum() + (th - mu) @ K @ (th - mu) + (((lng - lng.mean()) / sg) ** 2).sum(), L, D, G, W, h, S, R


def _lm(th, pos, ref, Y, N, q, cnt, mu, K, sg, err, iters):
    n, nb = Y.shape
    lng = np.zeros(n)
    S0 = np.clip(Y, 0.05 * N, None)  # variance from the data, fixed: keeps costs comparable between starts
    lam = 1e-2
    cur = _obj(th, lng, pos, ref, Y, N, q, cnt, mu, K, sg, err, S0)
    H = None
    for it in range(iters):
        c, L, D, G, W, h, S, R = cur
        w = W / (1 + R * R / 9.0)  # IRLS
        dS = np.concatenate([-D * S[None], np.zeros((n, n, nb))])  # (NP+n) x n x nb
        dS[NP + np.arange(n), np.arange(n)] = S
        # eliminate h per bin
        den = np.maximum((w * G * G).sum(0), 1e-300)
        pr = np.einsum("pjb,jb->pb", dS, w * G) / den
        dS = dS - pr[:, None] * G[None]
        sw = np.sqrt(w)
        Jm = (dS * sw).reshape(NP + n, -1)
        H = Jm @ Jm.T
        g = Jm @ ((Y - S) * sw).ravel()
        H[:NP, :NP] += K
        g[:NP] -= K @ (th - mu)
        Cg = (np.eye(n) - 1 / n) / sg**2
        H[NP:, NP:] += Cg + 1e-3 * np.ones((n, n)) / n
        g[NP:] -= Cg @ lng
        done = False
        for _ in range(8):
            step = np.linalg.solve(H + lam * np.diag(np.diag(H)), g)
            step[:NP] = np.clip(step[:NP], -2, 2)
            new = _obj(th + step[:NP], lng + step[NP:], pos, ref, Y, N, q, cnt, mu, K, sg, err, S0)
            if new[0] < c:
                th, lng = th + step[:NP], lng + step[NP:]
                done = c - new[0] < 1e-3 * (1 + abs(c)) * 0.1
                cur = new
                lam = max(lam / 5, 1e-6)
                break
            lam *= 6
        else:
            break
        if done:
            break
    c, L, D, G, W, h, S, R = cur
    dof = max(1, n * nb - nb - NP - n)
    return c, th, lng, H, float(np.sum(np.minimum(R * R, 9)) / dof)


def fit_optimum(pos, specs, bins: Bins, start, z_starts=None, prior=PRIOR, err=ERR, sx=3.0, sz=5.0, infl=4.0, iters=15):
    """Second stage: refit with the optimum (z0, x0, y0) as parameters and the prior optimum ~ N(start, (sz, sx, sx)^2).

    With a far-off stigmator the first stage cannot tell `far away` from `stigmator hardly acts` and can run off to
    infinity; the broad prior on the position settles that. infl: the likelihood is tempered by 1/infl, because the
    model errors of different bins are correlated (this also sets the scale of the returned covariance).
    """
    pos = np.asarray(pos, float)
    ref = pos[0].copy()
    f = joint_fit(pos, specs, bins, z_starts=z_starts, prior=prior, err=err)
    P, N = np.array([s[0] for s in specs]), np.array([s[1] for s in specs])
    q = (PI2 * (bins.fxx + bins.fyy), PI2 * (bins.fxx - bins.fyy), PI2 * 2 * bins.fxy)
    mu = np.zeros(NP)
    mu[0], mu[1] = start[0], prior["lnk2"][0]
    mu[2:4] = np.asarray(start, float)[1:] - ref[1:]
    sd = np.array([sz, prior["lnk2"][1], sx, sx] + [prior["m"]] * 4 + [prior["c"]] * 2)
    K = np.diag(1 / sd**2)
    if prior["sym"] > 0:
        for a, b, sg in ((4, 7, 1), (5, 6, -1)):
            v = np.zeros(NP)
            v[a], v[b] = 1, sg
            K += np.outer(v, v) / prior["sym"] ** 2
    best = None
    for g in f.tried[:3]:
        a0, M = g[2:4], g[4:8].reshape(2, 2)
        X0 = -np.linalg.solve(M.T @ M + 1e-4 * np.eye(2), M.T @ a0)
        d = X0 - mu[2:4]
        far = np.hypot(*d) / (1.5 * sx)
        t = g.copy()
        if far > 1:  # same direction, nearer, with a stronger stigmator
            X0 = mu[2:4] + d / far
            t[4:8] *= min(far, 10.0)
        t[2:4] = X0
        o = _lm(t, pos, ref, P - N, N, q, bins.count / 2, mu, infl * K, prior["lng"], dict(err, opt=1), iters)
        if best is None or o[0] < best[0]:
            best = o
    cost, th, lng, H, chi = best
    f.th, f.cost, f.lng, f.chi, f.k, f.M = th, cost, lng, chi, float(np.exp(th[1] / 2)), th[4:8].reshape(2, 2)
    f.opt = np.array([th[0], ref[1] + th[2], ref[2] + th[3]])
    C = infl * np.linalg.inv(H + 1e-9 * np.eye(len(H)))
    f.cov = C[np.ix_([0, 2, 3], [0, 2, 3])]
    f.sd = np.sqrt(np.clip(np.diag(f.cov), 0, None))
    return f
