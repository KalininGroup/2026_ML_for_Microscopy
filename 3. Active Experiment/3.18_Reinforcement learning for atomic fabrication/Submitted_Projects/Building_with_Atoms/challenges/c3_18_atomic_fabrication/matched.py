"""Planner for structures too large for exact.py. Each silicon atom alone is solved exactly (its best chance to reach each target site without
damage, stray moves included); atoms are assigned to sites so that the product of the chances is largest; the next command is the one with the
best expected product one step ahead. What it ignores: atoms in each other's way, and the budgets."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from atomfab_gym import silicon_sites, encode_action
from atomfab_gym.environments.lattice import Lattice


def alone(nb, free, sens, rates, targets, price=.002):
    """log of the best chance (minus price per exposure unit) of one atom: site x target."""
    n = len(nb); ok = free[nb] & free[:, None]; other = ok.sum(1, keepdims=True) - ok; p = rates[sens[nb].astype(int)]
    x, u, d = p[..., 0], p[..., 1], p[..., 2]; v = np.zeros((n, len(targets))); v[targets, np.arange(len(targets))] = 1; cost = price * np.arange(1, 4)
    for _ in range(400):
        w = v[nb] * ok[..., None]; slip = np.where(other[..., None] > 0, (w.sum(1, keepdims=True) - w) / np.maximum(other, 1)[..., None], v[:, None])
        q = x[..., None] * w[:, :, None] + u[..., None] * slip[:, :, None] + ((1 - x - u - d)[..., None] * v[:, None, None]) - cost[None, None, :, None]
        new = np.where(ok[..., None, None], q, 0).max((1, 2)); new[targets, np.arange(len(targets))] = 1; new = np.maximum(new, 1e-12)
        if np.abs(new - v).max() < 1e-7: break
        v = new
    return np.log(np.maximum(v, 1e-12))


class Matched:
    def __init__(self, design, settings, rates, price=.002):
        self.nb = Lattice(design.nx, design.ny).neighbors; n = len(self.nb); self.free = ~np.isin(np.arange(n), design.protected); self.sens = np.isin(np.arange(n), design.sensitive)
        self.rates, self.price = rates, price; self.c = alone(self.nb, self.free, self.sens, rates, list(design.target), price)

    def value(self, sites):
        m = self.c[sites]; r, k = linear_sum_assignment(-m); return np.exp(m[r, k].sum())

    def __call__(self, obs):
        s = np.array(silicon_sites(obs)); now = self.value(s); left = obs["budget"][1]; best = (-9, 0); taken = set(s.tolist())
        for a, site in enumerate(s):
            ok = [j for j in range(3) if self.free[self.nb[site, j]] and self.nb[site, j] not in taken]; V = {}
            for j in ok: z = s.copy(); z[a] = self.nb[site, j]; V[j] = self.value(z)
            for j in ok:
                o = [V[i] for i in ok if i != j]; slip = np.mean(o) if o else now
                for l in range(min(3, left)):
                    x, u, d = self.rates[int(self.sens[self.nb[site, j]]), l]
                    best = max(best, (x * V[j] + u * slip + (1 - x - u - d) * now - self.price * (l + 1), encode_action(a, j, l + 1)))
        return best[1]
