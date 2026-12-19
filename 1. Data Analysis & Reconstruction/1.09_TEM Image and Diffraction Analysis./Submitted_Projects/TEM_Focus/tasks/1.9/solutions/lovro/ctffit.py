"""CTF fitter for TEM-view challenge 3, part A.

Model of the power spectrum, per pixel k in an annulus:
    P(k) = b(|k|) + e(|k|) sin^2 chi(k) + f(|k|) sin 2chi(k)
with b, e, f smooth radial functions (B-spline bases) that enter linearly. For a trial aberration set
(C1, A1 cos2phi, A1 sin2phi) the spline coefficients are a weighted linear least-squares solve, and the residual is
the objective (a profile likelihood: the background, envelope and amplitude-contrast terms are never guessed).
The sin 2chi term absorbs amplitude contrast (sin^2(chi+phi0) is a mix of sin^2 chi, sin 2chi and a constant), and
the Cs k^4 term fixes the sign of the defocus.

Search: 1D defocus scan on the full model with zero astigmatism, a coarse 3D grid around the best few minima, then
Nelder-Mead. Uses the whole 224x224 image (the reference uses 128x128 tiles).
"""
import numpy as np
from scipy.optimize import minimize, lsq_linear
from scipy.ndimage import gaussian_filter


def wavelength_A(kV):
    V = kV * 1e3
    return 12.2643 / np.sqrt(V * (1 + 0.97845e-6 * V))


def bspline_basis(x, n, lo, hi):
    """Cubic B-spline basis with n functions on [lo, hi]."""
    from scipy.interpolate import BSpline
    k = 3
    inner = np.linspace(lo, hi, n - k + 1)
    t = np.r_[[lo] * k, inner, [hi] * k]
    B = np.empty((x.size, n))
    for i in range(n):
        c = np.zeros(n); c[i] = 1
        B[:, i] = BSpline(t, c, k, extrapolate=False)(x)
    return np.nan_to_num(B)


class CTFFit:
    def __init__(self, img, pixA=0.892857, kV=200, Cs_mm=1.2, kmin=0.06, kmax_frac=0.92, smooth=1.0, nb=10,
                 clip=4.0, polar=36, amp=False, bragg=(), bragg_hw=0.02, whittle=0, mode="ls"):
        self.whittle = whittle; self.mode = mode
        self.amp = amp
        img = np.asarray(img, dtype=np.float64)
        n = img.shape[0]
        self.lam = wavelength_A(kV); self.Cs = Cs_mm * 1e7
        # periodogram with a smooth edge taper (no hard edge cross in the spectrum)
        w1 = np.hanning(n) ** 0.5
        a = (img - img.mean()) * np.outer(w1, w1)
        P = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
        P = gaussian_filter(P, smooth) if smooth else P
        c = n // 2
        y, x = np.mgrid[:n, :n] - c
        dk = 1 / (n * pixA)
        kx, ky = x * dk, y * dk
        k = np.hypot(kx, ky)
        kmax = kmax_frac * c * dk
        m = (k >= kmin) & (k <= kmax) & (y >= 0) & ~((y == 0) & (x < 0))  # half plane (P is symmetric)
        for k0 in bragg:  # polycrystalline Au rings (111), (200), (220): not CTF
            m &= np.abs(k - k0) > bragg_hw
        # log spectrum minus a moving average of its rotational average (the reference's data term)
        Lg = np.log(P + 1e-30)
        rr = np.round(k / dk).astype(int)
        prof = np.bincount(rr.ravel(), Lg.ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
        hw = max(3, round(n / 28))
        bgp = np.array([prof[max(1, i - hw):i + hw + 1].mean() for i in range(len(prof))])
        Dlog = (Lg - np.interp(k, np.arange(len(bgp)), bgp))[m]
        kk, pp, ph = k[m], P[m], np.arctan2(ky[m], kx[m]) % np.pi
        # normalise by a radial median and clip Bragg spots / outliers
        r = np.round(kk / dk).astype(int)
        med = np.zeros(r.max() + 1)
        for ri in np.unique(r):
            med[ri] = np.median(pp[r == ri])
        pp = np.minimum(pp / med[r], clip)
        # polar binning (radial step dk, angular step dang): fewer points, same information
        if polar:
            ia = np.minimum((ph / np.pi * polar).astype(int), polar - 1)
            key = r * polar + ia
            u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
            kk = np.bincount(inv, kk) / cnt; pp = np.bincount(inv, pp) / cnt; Dlog = np.bincount(inv, Dlog) / cnt
            sx = np.bincount(inv, np.cos(2 * ph)); sy = np.bincount(inv, np.sin(2 * ph))
            ph = np.arctan2(sy, sx) / 2
            self.w = np.sqrt(cnt)
        else:
            self.w = np.ones_like(pp)
        self.k, self.k2, self.phi, self.P = kk, kk ** 2, ph, pp
        self.D = (Dlog - np.average(Dlog, weights=self.w ** 2))
        self.B = bspline_basis(kk, nb, kmin, kmax)
        self.dk, self.kmin, self.kmax = dk, kmin, kmax
        self.nev = 0
        self.dflim, self.a1lim = (-1e9, 1e9), 1e9

    def chi(self, df_nm, a1x_nm, a1y_nm):
        C1 = df_nm * 10 + (a1x_nm * 10) * np.cos(2 * self.phi) + (a1y_nm * 10) * np.sin(2 * self.phi)
        return np.pi * self.lam * C1 * self.k2 + 0.5 * np.pi * self.Cs * self.lam ** 3 * self.k2 ** 2

    def resid(self, p, ret=False):
        self.nev += 1
        pen = 0.0
        if p[0] < self.dflim[0] or p[0] > self.dflim[1] or np.hypot(p[1], p[2]) > self.a1lim:
            pen = 1e3 * (max(0, self.dflim[0] - p[0], p[0] - self.dflim[1]) + max(0, np.hypot(p[1], p[2]) - self.a1lim) + 1)
        ch = self.chi(*p)
        if self.mode == "corr":
            mm = -np.cos(2 * ch); w2 = self.w ** 2
            mm = mm - np.average(mm, weights=w2)
            return -float((w2 * self.D * mm).sum() / np.sqrt((w2 * mm * mm).sum() * (w2 * self.D * self.D).sum())) + pen
        s2, s2c = np.sin(ch) ** 2, np.sin(2 * ch)
        A = np.hstack([self.B, self.B * s2[:, None]] + ([s2c[:, None] * self.B[:, :1] * 0 + s2c[:, None]] if self.amp else []))
        Aw = A * self.w[:, None]
        nb = self.B.shape[1]
        lb = np.r_[[-np.inf] * nb, [0.0] * nb, [-np.inf] * (A.shape[1] - 2 * nb)]
        coef = lsq_linear(Aw, self.P * self.w, bounds=(lb, np.inf), method="bvls").x
        if self.whittle:
            for _ in range(self.whittle):
                M = np.maximum(A @ coef, 0.03)
                wi = self.w / M
                coef = lsq_linear(A * wi[:, None], self.P * wi, bounds=(lb, np.inf), method="bvls").x
            M = np.maximum(A @ coef, 0.03)
            q = self.P / M
            if ret:
                return M, coef
            return float((self.w ** 2 * (q - 1 - np.log(q))).sum()) + pen
        res = (self.P - A @ coef) * self.w
        if ret:
            return A @ coef, coef
        return float(res @ res) + pen

    def fit(self, df_range=(-165, -5), a1max=48, polish=True, guard=3.0):
        """Global grid on the robust correlation objective, Nelder-Mead from the best distinct minima, then (optional)
        a local polish with the least-squares spectrum model, accepted only if it stays within `guard` nm."""
        self.dflim, self.a1lim = df_range, a1max
        mode0 = self.mode
        self.mode = "corr"
        grid = []
        for d in np.arange(df_range[0], df_range[1] + 0.1, 2.5):
            for a in np.arange(0, a1max + 0.1, 4):
                for ang in (np.arange(0, 180, 12) if a > 0 else [0]):
                    t = np.deg2rad(2 * ang)
                    p = (d, a * np.cos(t), a * np.sin(t))
                    grid.append((self.resid(p), p))
        grid.sort(key=lambda g: g[0])
        starts = []
        for v, p in grid:
            if all(abs(p[0] - q[0]) > 6 or np.hypot(p[1] - q[1], p[2] - q[2]) > 6 for _, q in starts):
                starts.append((v, p))
            if len(starts) >= 5:
                break
        best = None
        for v0, p0 in starts:
            r = minimize(self.resid, np.array(p0), method="Nelder-Mead",
                         options=dict(xatol=0.01, fatol=1e-10, maxiter=800, initial_simplex=np.array(p0) + np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]])))
            if best is None or r.fun < best.fun:
                best = r
        x = best.x; out = dict(corr=float(-best.fun))
        if polish:
            self.mode = "ls"
            r = minimize(self.resid, x, method="Nelder-Mead",
                         options=dict(xatol=0.01, fatol=1e-10, maxiter=600, initial_simplex=x + np.array([[0, 0, 0], [0.7, 0, 0], [0, 0.7, 0], [0, 0, 0.7]])))
            if abs(r.x[0] - x[0]) < guard and np.hypot(*(r.x[1:] - x[1:])) < guard:
                out["polished"] = True; x = r.x
            else:
                out["polished"] = False
        self.mode = mode0
        df, ax, ay = x
        a1 = float(np.hypot(ax, ay)); ang = float(np.rad2deg(np.arctan2(ay, ax)) / 2) % 180
        out.update(defocus_nm=float(df), astigmatism_nm=a1, astigmatism_deg=ang, nev=self.nev)
        return out
