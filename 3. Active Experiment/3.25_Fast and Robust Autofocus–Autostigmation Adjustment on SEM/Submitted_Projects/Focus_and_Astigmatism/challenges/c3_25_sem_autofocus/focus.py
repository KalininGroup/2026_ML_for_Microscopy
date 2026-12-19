"""Focus and stigmation by inference: particles over (optimum, beam calibration), each explains the spectra of all images taken.

Image i at setting p_i has band power  P_ib = S_b exp(-alpha(M(p_i - optimum)) . B_b) + N : the specimen S_b is common to all
images and is solved for, so what is left is the blur, which is linear algebra in (focus, stig x, stig y)."""
import json
import numpy as np
from spectra import BASIS, COUNT, NR, NA

R0, R1, BAND = 6, 16, slice(9, 13)
c_ = COUNT.reshape(NR, NA).astype(float)
pool = lambda a: ((a * c_)[..., R0:R1, ::2] + (a * c_)[..., R0:R1, 1::2]) / (c_[R0:R1, ::2] + c_[R0:R1, 1::2])
B = pool(BASIS.reshape(3, NR, NA)).reshape(3, -1).astype(np.float32)
NB = B.shape[1]


def reduce(P):
    """Table entries (..., NR*NA) -> log band powers, noise floor, log sharpness."""
    p = P.reshape(*P.shape[:-1], NR, NA)
    return (np.log(pool(p)).reshape(*P.shape[:-1], NB).astype(np.float32), (p[..., 17, :] * c_[17]).sum(-1) / c_[17].sum(),
            np.log((p[..., BAND, :] * c_[BAND]).sum((-1, -2)) / c_[BAND].sum()))


def alpha(th, d):
    """th (k, 3): pixels of blur per step in focus and stigmation, angle; d (k, 3) or (m, k, 3) steps from the optimum."""
    a = th[:, 0] * d[..., 0]
    x, y, c, s = d[..., 1], -d[..., 2], np.cos(th[:, 2]), np.sin(th[:, 2])
    b, e = th[:, 1] * (c * x - s * y), th[:, 1] * (s * x + c * y)
    return np.stack([a * a + b * b + e * e, 2 * a * b, 2 * a * e], -1)


class Knowledge:
    """All that comes from the training volumes: beam calibrations, typical specimen spectrum, expert's offset."""

    def __init__(self, vols, tables, beam):
        self.th = np.array([beam[v][:3] for v in vols], np.float32)
        Y = []
        for v in vols:
            y, n, _ = reduce(tables[v]["P"][tuple(tables[v]["half"] + 2)])
            Y.append(np.log(np.maximum(np.exp(y) - n * .97, .02 * n) / n))
        Y = np.array(Y)
        self.m = Y.mean(0).astype(np.float32)
        C = np.cov(Y.T) + .3 ** 2 * np.eye(NB)
        self.L = np.linalg.cholesky(np.linalg.inv(C)).astype(np.float32)


class Focus:
    def __init__(self, know, rng, k=1500, s=.3, common=.15, temper=.35, jitter=.2, reach=5.5):
        self.K, self.rng, self.k, self.s, self.common, self.temper, self.jitter, self.reach = know, rng, k, s, common, temper, jitter, reach
        i = rng.integers(len(know.th), size=k)
        self.o = rng.uniform(-reach, reach, (k, 3)).astype(np.float32)
        z = rng.standard_normal((k, 3)).astype(np.float32)
        self.th = know.th[i] * np.exp(np.c_[.2 * z[:, :2], 0 * z[:, 0]]).astype(np.float32)
        self.th[:, 2] += .07 * z[:, 2]
        self.p, self.y, self.n, self.f = [], [], [], []
        self.ll = np.zeros(k, np.float32)
        self.pr = self.logprior(self.th)

    def logprior(self, th):
        d = (np.log(th[:, None, :2]) - np.log(self.K.th[None, :, :2])) / .2
        a = (th[:, None, 2] - self.K.th[None, :, 2]) / .07
        return np.log(np.exp(-.5 * ((d ** 2).sum(-1) + a ** 2)).sum(1) + 1e-30)

    def loglik(self, o, th, want=False):
        p, y, N = np.array(self.p, np.float32), np.array(self.y), .97 * min(self.n)
        T = np.exp(-(alpha(th, p[:, None] - o) @ B))                                    # (n, k, bins)
        e = np.exp(y)[:, None]; w = 1 / (e * e)
        num, den = (T * (e - N) * w).sum(0), (T * T * w).sum(0)
        # specimen: least squares, pulled to a typical spectrum where the images say nothing
        S0 = N * np.exp(self.K.m); lam = 1e-3 / S0 ** 2
        S = np.maximum((num + lam * S0) / (den + lam), .02 * N)
        r = y[:, None] - np.log(S * T + N)
        g = r.mean(-1, keepdims=True); g = g * (self.common ** 2 / (self.common ** 2 + self.s ** 2 / NB * 6))
        l = -2 * np.log1p((r - g) ** 2 / (4 * self.s ** 2)).sum(-1).sum(0) * self.temper - .5 * (g[..., 0] ** 2).sum(0) / self.common ** 2
        q = (np.log(S / N) - self.K.m) @ self.K.L
        l = l - .5 * (q * q).sum(-1) * self.temper
        return (l, S, N) if want else l

    def add(self, p, image_numbers):
        y, n, f = image_numbers
        self.p.append(p), self.y.append(y), self.n.append(n), self.f.append(f)
        new = self.loglik(self.o, self.th); beta = 0.
        old = self.ll
        while beta < 1:
            lo, hi = beta, 1.
            for _ in range(12):
                mid = (lo + hi) / 2; a = (mid - beta) * (new - old); a = np.exp(a - a.max())
                lo, hi = (mid, hi) if a.sum() ** 2 / (a * a).sum() > .4 * self.k else (lo, mid)
            b = 1. if hi > .999 else max(lo, beta + .01)
            a = (b - beta) * (new - old); a = np.exp(a - a.max())
            i = self.rng.choice(self.k, self.k, p=a / a.sum()); beta = b
            self.o, self.th, self.pr, new, old = self.o[i], self.th[i], self.pr[i], new[i], old[i]
            for sc in (1., .35, .12) if b < 1 else (1., .5, .25, .12):
                self.move(sc, None if b == 1 else (b, old), new)
                new = self.ll
                if b < 1:
                    old = self.old_at()
        self.ll = new

    def old_at(self):
        last = self.p.pop(), self.y.pop(), self.n.pop()
        l = self.loglik(self.o, self.th) if self.p else np.zeros(self.k, np.float32)
        self.p.append(last[0]), self.y.append(last[1]), self.n.append(last[2])
        return l

    def move(self, sc, mix, cur):
        r = self.rng
        j = r.integers(self.k, size=(2, self.k))                                        # differential evolution steps
        g = sc * 1.2 / np.sqrt(2 * 6)
        x = np.c_[self.o, np.log(self.th[:, :2]), self.th[:, 2]]
        step = g * (x[j[0]] - x[j[1]]) + sc * np.array([.05, .05, .05, .02, .02, .01]) * r.standard_normal(x.shape)
        q = (x + step).astype(np.float32)
        o, th = q[:, :3], np.c_[np.exp(q[:, 3:5]), q[:, 5]]
        ok = (np.abs(o) < self.reach).all(1)
        pr, l = self.logprior(th), self.loglik(o, th)
        if mix is None:
            d = l - cur
        else:                                                                           # tempered between the last two posteriors
            b, old = mix
            keep = self.o, self.th; self.o, self.th = o, th; lo = self.old_at(); self.o, self.th = keep
            d = b * (l - cur) + (1 - b) * (lo - old)
        acc = ok & (np.log(r.random(self.k)) < d + pr - self.pr)
        self.o, self.th = np.where(acc[:, None], o, self.o), np.where(acc[:, None], th, self.th)
        self.pr, self.ll = np.where(acc, pr, self.pr), np.where(acc, l, cur)

    def belief(self, visited=.02):
        """Probability of each lattice point being the sharpest; a visited point that was beaten is (almost) excluded."""
        g = np.round(self.o + self.jitter * self.rng.standard_normal(self.o.shape)).astype(int)
        u, n = np.unique(g, axis=0, return_counts=True); w = n / self.k
        best = self.p[int(np.argmax(self.f))]
        for i, p in enumerate(self.p):
            hit = (u == p).all(1)
            if tuple(p) != tuple(best):
                w[hit] *= visited
        o = np.argsort(-w); w = w / w.sum()
        return u[o], w[o], best

    def probe(self, reach=5):
        """The setting whose image would differ most between particles (variance of its predicted log spectrum)."""
        i = self.rng.choice(self.k, 48, replace=False)
        o, th = self.o[i], self.th[i]
        _, S, N = self.loglik(o, th, True)
        m = np.round(np.median(self.o, 0)).astype(int)
        c = np.stack(np.meshgrid(*[np.arange(-3, 4)] * 3, indexing="ij"), -1).reshape(-1, 3) + m
        c = c[self.rng.choice(len(c), 120, replace=False)]
        seen = {tuple(p) for p in self.p}
        c = np.array([q for q in c if tuple(q) not in seen])
        out = (np.abs(c[:, None] - self.o[None, ::10]).max(-1) > reach).mean(1)
        t = np.log(S * np.exp(-(alpha(th, c[:, None] - o) @ B)) + N)
        v = np.log1p(t.var(1) / self.s ** 2).sum(-1)
        v[out > .03] = -1
        return tuple(int(a) for a in c[v.argmax()])


def control(look, know, rng, tau=.6, go=.25, cap=14, **kw):
    """look(p) -> reduce(...) of the image at p, steps relative to the start. Returns the chosen setting and the images used."""
    F = Focus(know, rng, **kw); here = (0, 0, 0)
    F.add(here, look(here))
    while True:
        u, w, best = F.belief()
        top = tuple(int(a) for a in u[0])
        if (top == tuple(best) and w[0] > tau) or len(F.p) >= cap:
            break
        if top != tuple(best) and w[0] > go:
            q = top
        elif top == tuple(best) and len(u) > 1 and w[0] > go:
            q = tuple(int(a) for a in u[1])                                             # its strongest rival
        else:
            q = F.probe()
        if q in {tuple(p) for p in F.p}:
            q = F.probe()
        F.add(q, look(q)); here = q
    best = tuple(int(a) for a in best)
    n = len(F.p) + (here != best)                                                       # going back costs an image
    return best, n, F
