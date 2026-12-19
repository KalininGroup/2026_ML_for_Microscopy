"""Robust nearest-reference matching over extracted physical features.

D_p = sum_j w_j rho((f_j - b_j - mu_pj) / s_j) / sum_j w_j with Huber rho, equal total weight per family, a common
coordinate set J for all candidates (query-available and finite for every template), family-level fallback to a
frozen whole-support summary, and the deterministic tie rule ascending (theta, eps, w0w1).
The optional 'mahalanobis' distance (a3/alternative) uses a shrunk residual correlation on the same coordinates.
"""
import numpy as np

DEFAULT = (1.04, 7.0, 0.8)   # predeclared degenerate-input answer: centre of the grid


def huber(z, c):
    a = np.abs(z)
    return np.where(a <= c, 0.5 * a * a, c * (a - 0.5 * c))


class Matcher:
    def __init__(self, rows, mu, features, params):
        self.rows = rows
        self.points = np.array([(r["theta"], r["eps"], r["w0w1"]) for r in rows], dtype=float)
        self.col = {name: i for i, name in enumerate(features)}
        self.mu = np.asarray(mu, dtype=float)
        self.families = {fam: list(v) for fam, v in params["families"].items()}
        self.fallback = dict(params["fallback"])
        self.bias = {k: float(v) for k, v in params["bias"].items()}
        self.scale = {k: float(v) for k, v in params["scale"].items()}
        self.c = float(params.get("huber", 1.5))
        self.distance = params.get("distance", "huber")
        self.shrink = float(params.get("shrink", 0.3))
        self.clip = float(params.get("clip", 4.0))
        self.corr_names = list(params.get("corr_names", []))
        self.corr = np.asarray(params.get("corr", []), dtype=float)
        self.default = tuple(params.get("default", DEFAULT))
        # Coordinates usable only if every template provides them.
        self.complete = {name for name, i in self.col.items() if np.isfinite(self.mu[:, i]).all()}

    def coordinates(self, f):
        """[(family, feature)] used for this query, and the families that fell back."""
        J, fell = [], []
        for fam, names in self.families.items():
            use = [n for n in names if n in self.complete and np.isfinite(f.get(n, np.nan))]
            if not use:
                fb = self.fallback.get(fam)
                if fb is not None and fb in self.complete and np.isfinite(f.get(fb, np.nan)):
                    use = [fb]
                    fell.append(fam)
            J += [(fam, n) for n in use]
        return J, fell

    def distances(self, f):
        J, fell = self.coordinates(f)
        if not J:
            return None, J, fell
        names = [n for _, n in J]
        x = np.array([f[n] - self.bias.get(n, 0.0) for n in names])
        s = np.array([self.scale[n] for n in names])
        z = (x[None, :] - self.mu[:, [self.col[n] for n in names]]) / s[None, :]
        if self.distance == "mahalanobis":
            idx = [self.corr_names.index(n) for n in names]
            R = (1 - self.shrink) * self.corr[np.ix_(idx, idx)] + self.shrink * np.eye(len(idx))
            zc = np.clip(z, -self.clip, self.clip)
            D = np.einsum("pi,ij,pj->p", zc, np.linalg.inv(R), zc) / len(idx)
        else:
            count = {}
            for fam, _ in J:
                count[fam] = count.get(fam, 0) + 1
            w = np.array([1.0 / count[fam] for fam, _ in J])
            D = (huber(z, self.c) * w[None, :]).sum(axis=1) / w.sum()
        return D, J, fell

    def select(self, f):
        """(theta, eps, w0w1), index or None, coordinates, fallback families."""
        D, J, fell = self.distances(f)
        if D is None or not np.isfinite(D).any():
            return self.default, None, J, fell
        D = np.where(np.isfinite(D), D, np.inf)
        best = int(np.flatnonzero(D <= D.min() + 1e-12)[0])   # rows are sorted by (theta, eps, w0w1)
        return tuple(float(v) for v in self.points[best]), best, J, fell
