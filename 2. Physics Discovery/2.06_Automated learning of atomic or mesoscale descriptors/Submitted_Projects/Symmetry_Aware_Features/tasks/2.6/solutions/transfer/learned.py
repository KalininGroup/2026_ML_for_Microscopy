"""Learn a six-number descriptor and decision rule for binary texture images.

Training labels are arbitrary integers. No rotation tables, distances, tied
directions, transformed training samples, temperature or interaction metadata.
Local filters, periodic boundaries, averaging and a one-sided margin are priors.
"""
import numpy as np

OFFSETS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def batch(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or not x.size or min(x.shape[1:]) < 3 or not np.all(abs(x) == 1):
        raise ValueError("Expected a batch of binary -1/+1 fields")
    return x


def select(x, y):
    """Regress the center on all surrounding sites per training class.
    Retain the stronger side of the largest coefficient gap."""
    z = np.stack([np.roll(x, d, (1, 2)) for d in OFFSETS], axis=-1)
    coefs = []
    for c in np.unique(y):
        u = z[y == c].reshape(-1, len(OFFSETS)).astype(float)
        v = x[y == c].ravel().astype(float)
        coefs.append(np.linalg.solve(u.T @ u + np.eye(len(OFFSETS)), u.T @ v))
    strength = np.mean(np.abs(coefs), axis=0)
    order = np.argsort(strength)
    cut = 1 + np.diff(strength[order]).argmax()
    return sorted(order[cut:].tolist()), strength


def response(x, indices):
    out = np.zeros_like(x)
    for i in indices:
        out += np.roll(x, OFFSETS[i], (1, 2))
    return out / len(indices)


class Multiscale:
    def fit(self, x, y):
        x, y = batch(x), np.asarray(y)
        if y.shape != (len(x),) or y.dtype.kind not in 'iu':
            raise ValueError("Expected one integer class per field")
        self.active, self.strength = select(x, y)
        self.rest = [i for i in range(len(OFFSETS)) if i not in self.active]
        return self

    def transform(self, x):
        x = batch(x)
        a = response(x, self.active)
        b = response(x, self.rest)
        aa = response(a, self.active)

        def avg(u):
            return u.mean((1, 2), dtype=float)

        return np.column_stack((avg(a*x), avg(b*x), avg(a*a), avg(a*a*a*a),
                                avg(aa*aa), avg(aa*a)))


class Local:
    """Compare adjacent classes ordered by mean local agreement.
    Allocate 85% of wide training gaps to declining predictability.
    Use regularized linear separation when the gap is narrow."""
    def fit(self, f, y):
        self.classes = sorted(np.unique(y), key=lambda c: f[y == c, 0].mean())
        self.planes, self.edges = [], []
        for i, j in zip(self.classes, self.classes[1:]):
            a, b = f[y == i], f[y == j]
            ma, mb = a.mean(0), b.mean(0)
            left, right = a[:, 0].max(), b[:, 0].min()
            if right - left > .25 * (mb[0] - ma[0]):
                w = np.eye(f.shape[1])[0]
                t = left + .15 * (right - left)
            else:
                cov = np.cov(a.T) + np.cov(b.T)
                w = np.linalg.solve(cov + .001*np.diag(cov.diagonal()), mb - ma)
                w /= w @ (mb - ma)
                t = w @ ((ma + mb) / 2)
            self.planes.append((w, t))
            self.edges.append([w.tolist(), float(t)])
        return self

    def predict(self, f):
        result = np.full(len(f), self.classes[0])
        for c, (w, t) in zip(self.classes[1:], self.planes):
            result[f @ w > t] = c
        return result


class Model(Multiscale):
    def fit(self, x, y):
        super().fit(x, y)
        self.rule = Local().fit(self.transform(x), np.asarray(y))
        return self

    def predict(self, x):
        return self.rule.predict(self.transform(x))
