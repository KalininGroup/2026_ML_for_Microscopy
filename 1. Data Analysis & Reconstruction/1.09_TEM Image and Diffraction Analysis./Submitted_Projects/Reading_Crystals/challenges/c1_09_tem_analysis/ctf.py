"""Defocus and two-fold astigmatism from one TEM image: the whole power spectrum is fitted at once.

P(k, angle) = A(k) sin^2(chi + w) + B(k),  chi = pi lam D(angle) k^2 + pi/2 Cs lam^3 k^4,  D = defocus + A1 cos 2(angle - axis).
A and B are smooth positive curves solved inside every trial. The quantity compared is always the same: the likelihood of a power spectrum,
whose values scatter in proportion to their mean (exponential distribution), so the dark rings count as much as the bright ones.

Two faults of the first version are corrected here. It divided the spectrum by its running mean over a few rings, which erases the dark rings
themselves when they are nearly circles (small astigmatism); and it stopped at 0.40 1/A, where a weakly defocused image has no ring yet."""
import numpy as np
from scipy.optimize import minimize

NA = 36  # sectors over 180 degrees


def hats(t, m): return np.stack([np.clip(1 - np.abs(t * (m - 1) - j), 0, 1) for j in range(m)], 1)


class Fit:
    def __init__(self, img, pix, kV=200., Cs=1.2, kmax=.54, kmin=.06, w=-.1, smooth=3, knots=6, top=8):
        n = img.shape[0]; V = kV * 1e3; self.lam = 12.2643 / np.sqrt(V * (1 + .978476e-6 * V)); self.Cs = Cs * 1e7; self.w, self.top, self.knots = w, int(top), int(knots)
        x = img / img.mean() - 1; h = np.hanning(n); P = np.abs(np.fft.fftshift(np.fft.fft2(x * np.outer(h, h)))) ** 2
        f = np.fft.fftshift(np.fft.fftfreq(n, pix)); kx, ky = np.meshgrid(f, f); k = np.hypot(kx, ky); a = np.mod(np.arctan2(ky, kx), np.pi)
        dk = 1 / (n * pix); m = (k > kmin) & (k < kmax) & (kx >= 0); P, k, a = P[m] + 1e-12, k[m], a[m]; rad = (k / dk).astype(int)
        u, inv = np.unique(rad * NA + np.minimum((a / np.pi * NA).astype(int), NA - 1), return_inverse=True); c = np.bincount(inv)
        g = np.exp(np.bincount(inv, np.log(P)) / c + .5772)                                  # log mean: the Bragg spots of gold weigh little
        ring = u // NA; R = np.unique(ring); q = np.array([g[ring == r].mean() for r in R]); z = (R - R.mean()) / np.ptp(R) * 2
        s = np.exp(np.polyval(np.polyfit(z, np.log(q), int(smooth)), z))                     # only the slow fall of the spectrum is divided out
        run = np.convolve(np.pad(q / s, 3, "edge"), np.ones(7) / 7, "valid")                 # first guess of the mean, only to start the weights
        mean = lambda v: np.bincount(inv, v) / c; t = lambda k: (k - kmin) / (kmax - kmin)
        kb = mean(k); self.bins = dict(k=kb, c2=mean(np.cos(2 * a)), s2=mean(np.sin(2 * a)), y=g / np.interp(ring, R, s), n=c.astype(float), H=hats(t(kb), self.knots), mu0=np.interp(ring, R, run))
        self.pixels = dict(k=k, c2=np.cos(2 * a), s2=np.sin(2 * a), y=P / np.interp(rad, R, s), n=np.ones(len(k)), H=hats(t(k), self.knots), mu0=np.interp(rad, R, run))

    def cost(self, p, F=None, steps=3, clip=5.):
        """-log likelihood per pixel. p = defocus, A1 cos(2 axis), A1 sin(2 axis), in nm. Strong spots are cut at `clip` times the mean."""
        F = F or self.bins; D = p[0] + p[1] * F["c2"] + p[2] * F["s2"]; chi = np.pi * self.lam * D * 10 * F["k"] ** 2 + .5 * np.pi * self.Cs * self.lam ** 3 * F["k"] ** 4
        X = np.concatenate([F["H"] * (np.sin(chi + self.w) ** 2)[:, None], F["H"]], 1); mu = np.clip(F["mu0"], .03, None)
        for _ in range(steps):
            W = X * (F["n"] / mu ** 2)[:, None]; b = np.linalg.solve(W.T @ X + 1e-2 * np.eye(X.shape[1]), W.T @ np.minimum(F["y"], clip * mu)); mu = np.clip(X @ np.maximum(b, 0), .01, None)
        return float((F["n"] * (np.log(mu) + np.minimum(F["y"] / mu, clip))).sum() / F["n"].sum())

    def refine(self, p, F=None, size=3., **k):
        p = np.array(p, float); return minimize(self.cost, p, args=(F,), method="Nelder-Mead", options=dict(initial_simplex=p + np.r_[np.zeros((1, 3)), size * np.eye(3)], xatol=.02, fatol=1e-7, **k))

    def run(self, df=(-175, 5), extra=()):
        grid = []
        for d in np.arange(df[0], df[1], 4.):
            for A in (0, 5, 10, 16, 24, 32, 40):
                for t in ([0] if A == 0 else np.arange(0, 180, 180 / min(12, 4 + A // 3))): v = np.radians(2 * t); p = (d, A * np.cos(v), A * np.sin(v)); grid.append((self.cost(p, steps=2), p))
        grid += [(-9, tuple(e)) for e in extra]; grid.sort(key=lambda q: q[0]); far = lambda p, S, r: all(np.linalg.norm(np.subtract(p, q)) > r for q in S); start = []
        for _, p in grid:
            if far(p, start, 7): start.append(p)
            if len(start) == self.top: break
        sol = []
        for o in sorted((self.refine(p) for p in start), key=lambda o: o.fun):
            if far(o.x, [q.x for q in sol], 1.): sol.append(o)
        sol = sorted((self.refine(o.x, self.pixels, 1., maxfev=70) for o in sol[:3]), key=lambda o: o.fun); o = sol[0]; alt = [q.fun for q in sol[1:] if not np.linalg.norm(q.x - o.x) < 4]
        return dict(defocus_nm=o.x[0], astigmatism_nm=float(np.hypot(*o.x[1:])), astigmatism_deg=float(np.degrees(np.arctan2(o.x[2], o.x[1])) / 2 % 180), cost=o.fun, margin=(min(alt) - o.fun) if alt else 1.)
