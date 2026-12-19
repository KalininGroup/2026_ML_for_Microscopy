"""Defocus and two-fold astigmatism from one TEM image: the whole power spectrum is fitted at once.

P(k, angle) = A(k) sin^2(chi + w) + B(k),  chi = pi lam D(angle) k^2 + pi/2 Cs lam^3 k^4,  D = defocus + A1 cos 2(angle - axis).
A and B are smooth curves solved by linear least squares for every trial, so nothing has to be subtracted by hand."""
import numpy as np
from scipy.optimize import minimize

NA = 36


class Fit:
    def __init__(self, img, pix, kV=200., Cs=1.2, kmax=.40, kmin=.06, w=-.1, rounds=2, top=6, pixels=1, knots=10, shy=0.):
        n = img.shape[0]; V = kV * 1e3; self.lam = 12.2643 / np.sqrt(V * (1 + .978476e-6 * V)); self.Cs = Cs * 1e7; self.shy = shy; self.knots = int(knots); self.top, self.pixels = top, pixels; self.w, self.rounds = w, int(rounds)
        x = img / img.mean() - 1; h = np.hanning(n); P = np.abs(np.fft.fftshift(np.fft.fft2(x * np.outer(h, h)))) ** 2
        f = np.fft.fftshift(np.fft.fftfreq(n, pix)); kx, ky = np.meshgrid(f, f); k = np.hypot(kx, ky); a = np.mod(np.arctan2(ky, kx), np.pi)
        dk = 1 / (n * pix); m = (k > kmin) & (k < kmax) & (kx >= 0); rad, ang = (k[m] / dk).astype(int), np.minimum((a[m] / np.pi * NA).astype(int), NA - 1)
        u, inv = np.unique(rad * NA + ang, return_inverse=True); c = np.bincount(inv)
        g = np.exp(np.bincount(inv, np.log(P[m] + 1e-12)) / c); g = g * np.exp(.5772)              # log mean: Bragg spots of gold weigh little
        self.k, ph = np.bincount(inv, k[m]) / c, np.bincount(inv, np.exp(2j * a[m]).real) / c; self.c2, self.s2 = ph, np.bincount(inv, np.sin(2 * a[m])) / c
        ring = rad_of = u // NA; q = np.array([g[ring == r].mean() for r in np.unique(ring)]); base = np.interp(ring, np.unique(ring), np.convolve(np.pad(q, 3, "edge"), np.ones(7) / 7, "valid"))
        self.y, self.W = g / base, np.sqrt(c); t = (self.k - kmin) / (kmax - kmin)
        bas = lambda m_: np.stack([np.clip(1 - np.abs(t * (m_ - 1) - j), 0, 1) for j in range(m_)], 1)
        # every pixel of the spectrum on its own, for the last refinement
        self.full = dict(k=k[m], c2=np.cos(2 * a[m]), s2=np.sin(2 * a[m]), y=P[m] / np.interp(rad, np.unique(ring), np.convolve(np.pad(q, 3, "edge"), np.ones(7) / 7, "valid")))
        u_ = (k[m] - kmin) / (kmax - kmin); self.full["B"] = np.stack([np.clip(1 - np.abs(u_ * 9 - j), 0, 1) for j in range(10)], 1)
        self.full["A"] = np.stack([np.clip(1 - np.abs(u_ * (self.knots - 1) - j), 0, 1) for j in range(self.knots)], 1)
        self.BA, self.BB = bas(8), bas(8); self.sst = ((self.W * (self.y - np.average(self.y, weights=self.W ** 2))) ** 2).sum()

    def chi(self, D): return np.pi * self.lam * D * 10 * self.k ** 2 + .5 * np.pi * self.Cs * self.lam ** 3 * self.k ** 4

    def cost(self, p, w=None, coarse=False):
        """p = defocus, A1 cos(2 axis), A1 sin(2 axis), in nm. Returns the unexplained share of the spectrum."""
        s = np.sin(self.chi(p[0] + p[1] * self.c2 + p[2] * self.s2) + (self.w if w is None else w)) ** 2
        X = np.concatenate([self.BA * s[:, None], self.BB], 1) * self.W[:, None]; y = self.y * self.W
        G = X.T @ X + 1e-3 * np.eye(X.shape[1]); b = X.T @ y; a = np.linalg.solve(G, b)
        neg = np.minimum(a[:8], 0); return (y @ y - 2 * a @ b + a @ (X.T @ X) @ a) / self.sst + .02 * (neg ** 2).sum()

    def model(self, p, W):
        s = np.sin(self.chi(p[0] + p[1] * self.c2 + p[2] * self.s2) + self.w) ** 2; X = np.concatenate([self.BA * s[:, None], self.BB], 1)
        return X @ np.linalg.lstsq(X * W[:, None], self.y * W, rcond=None)[0]

    def whittle(self, p, steps=4, clip=5.):
        """-log likelihood of the pixels (exponential around their mean), strong spots cut at `clip` times the mean."""
        F = self.full; D = p[0] + p[1] * F["c2"] + p[2] * F["s2"]; c = np.pi * self.lam * D * 10 * F["k"] ** 2 + .5 * np.pi * self.Cs * self.lam ** 3 * F["k"] ** 4
        X = np.concatenate([F["A"] * (np.sin(c + self.w) ** 2)[:, None], F["B"]], 1); mu = getattr(self, "_mu", None); mu = np.ones(len(c)) if mu is None else mu
        for _ in range(steps):
            w = 1 / mu ** 2; y = np.minimum(F["y"], clip * mu); a = np.linalg.solve(X.T @ (X * w[:, None]) + 1e-2 * np.eye(X.shape[1]), X.T @ (y * w)); a[:self.knots] = np.maximum(a[:self.knots], 0); mu = np.clip(X @ a, .03, None)
        self._mu = mu; r = np.minimum(F["y"] / mu, clip); return float((np.log(mu) + r).mean())

    def run(self, df=(-175, 5), extra=()):
        best = []
        for d in np.arange(df[0], df[1], 4.):
            for A in (0, 5, 10, 16, 24, 32, 40):
                for t in ([0] if A == 0 else np.arange(0, 180, 180 / min(12, 4 + A // 3))): v = np.radians(2 * t); p = (d, A * np.cos(v), A * np.sin(v)); best.append((self.cost(p), p))
        best += [(-1, tuple(e)) for e in extra]
        best.sort(key=lambda q: q[0]); sol = []
        for c, p in best[:int(self.top * 10)]:
            if all(np.linalg.norm(np.subtract(p, q[1])) > 7 for q in sol): sol.append((c, p))
        out = [minimize(self.cost, p, method="Nelder-Mead", options=dict(initial_simplex=np.array(p) + np.r_[np.zeros((1, 3)), 3 * np.eye(3)], xatol=.02, fatol=1e-6)) for _, p in sol[:int(self.top)]]
        W0, keep = self.W, []                                                               # a spectrum fluctuates in proportion to its mean: the dark rings are the sharp evidence
        for o in sorted(out, key=lambda o: o.fun)[:int(self.top) // 2 + 2]:
            x = o.x
            for _ in range(self.rounds):
                self.W = W0 / np.clip(self.model(x, W0), .12, None); self.W *= np.sqrt((W0 ** 2).sum() / (self.W ** 2).sum()); m = np.average(self.y, weights=self.W ** 2); self.sst = ((self.W * (self.y - m)) ** 2).sum()
                x = minimize(self.cost, x, method="Nelder-Mead", options=dict(initial_simplex=x + np.r_[np.zeros((1, 3)), 2 * np.eye(3)], xatol=.02, fatol=1e-6)).x
            self.W = W0 / np.clip(self.model(x, W0), .12, None); mu = self.model(x, self.W); o.x = x; o.fun = float((W0 ** 2 * (np.log(np.clip(mu, .03, None)) + self.y / np.clip(mu, .03, None))).sum() / (W0 ** 2).sum()); keep.append(o); self.W = W0
        out = keep
        if self.pixels:
            out = sorted(out, key=lambda o: o.fun)[:5]
            for o in out:                                                                    # both likelihoods must like the solution
                self._mu = None; q = minimize(self.whittle, o.x, method="Nelder-Mead", options=dict(initial_simplex=o.x + np.r_[np.zeros((1, 3)), 2 * np.eye(3)], xatol=.03, fatol=1e-7, maxfev=90))
                o.x, o.fun = q.x, o.fun + q.fun + self.shy * np.hypot(*q.x[1:]) / 40
        out.sort(key=lambda o: o.fun); o = out[0]; alt = [q.fun for q in out[1:] if np.linalg.norm(q.x - o.x) > 4]
        return dict(defocus_nm=o.x[0], astigmatism_nm=float(np.hypot(*o.x[1:])), astigmatism_deg=float(np.degrees(np.arctan2(o.x[2], o.x[1])) / 2 % 180), cost=o.fun, margin=(min(alt) - o.fun) if alt else 1.)
