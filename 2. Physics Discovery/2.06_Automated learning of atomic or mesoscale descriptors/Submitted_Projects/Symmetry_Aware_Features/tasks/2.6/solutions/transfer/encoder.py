"""Supervised image descriptors, fitted independently of the readout."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from learned import batch, Multiscale, Local
from original import physics_descriptors, radial_power_spectrum


class Radial:
    def fit(self, x, y):
        self.proj = make_pipeline(StandardScaler(), PCA(4, random_state=42))
        self.proj.fit(radial_power_spectrum(batch(x)))
        self.sign = np.sign(self.proj[-1].components_[0, 0]) or 1.
        return self

    def transform(self, x):
        f = self.proj.transform(radial_power_spectrum(batch(x)))
        f[:, 0] *= self.sign
        return f


class Physics:
    def fit(self, x, y):
        return self

    def transform(self, x):
        return physics_descriptors(batch(x))


class Symmetric(Local):
    """Same ordering and covariance rule as Local. Move only wide thresholds."""
    def __init__(self, use_gap=True):
        self.use_gap = use_gap

    def fit(self, f, y):
        self.classes = sorted(np.unique(y), key=lambda c: f[y == c, 0].mean())
        self.planes, self.edges = [], []
        for i, j in zip(self.classes, self.classes[1:]):
            a, b = f[y == i], f[y == j]
            ma, mb = a.mean(0), b.mean(0)
            left, right = a[:, 0].max(), b[:, 0].min()
            if self.use_gap and right - left > .25 * (mb[0] - ma[0]):
                w = np.eye(f.shape[1])[0]
                t = left + .5 * (right - left)
            else:
                cov = np.cov(a.T) + np.cov(b.T)
                w = np.linalg.solve(cov + .001*np.diag(cov.diagonal()), mb - ma)
                w /= w @ (mb - ma)
                t = w @ ((ma + mb) / 2)
            self.planes.append((w, t))
            self.edges.append([w.tolist(), float(t)])
        return self


def fit(method, x, y):
    feature, rule = method.split('_')
    encoder = dict(learned=Multiscale, radial=Radial, physics=Physics)[feature]().fit(x, y)
    readout = {'original': Local, 'mid': Symmetric, 'linear': lambda: Symmetric(False),
               'logit': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}[rule]()
    f = encoder.transform(x)
    return encoder, readout.fit(f, np.asarray(y)), f
