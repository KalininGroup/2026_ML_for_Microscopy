"""Baseline matcher: the bar to beat.

Assume the nominal gate calibration (nu = V_g / 9.5 V), normalise every gate column to unit mean, smooth by 1.5 meV
along bias, and pick the grid cascade with the highest Pearson correlation over |V| <= 60 mV. Candidates are all
IPT cascades rendered without any distortion. It ignores calibration errors, which is exactly where it fails.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .io import theory_index, load_theory
from ._pseudoexp import Grid, make_pseudo, nuisance_off

EMAX, STEP, DV = 60.0, 0.05, 9.5


def prep(didv, bias):
    sel = np.abs(bias) <= EMAX
    M = np.clip(didv[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    return gaussian_filter1d(M, 1.5 / (bias[1] - bias[0]), axis=0)


class Baseline:
    def __init__(self, bias=None):
        self.bias = Grid.like("wong2020-low").bias if bias is None else bias
        self.nu_fine = np.round(np.arange(-4, 4.0001, STEP), 3)
        self.index = theory_index()
        self.cand = {}
        for r in self.index:
            pe = make_pseudo(load_theory(r["name"]), nuisance_off(), Grid(self.bias, DV * self.nu_fine),
                             max_nu_gap=0.151, clip_gate=False, noise=False)
            self.cand[r["name"]] = prep(pe["didv"], self.bias)

    def scores(self, didv, gate):
        """Correlation with every grid cascade; didv on the same bias grid, (n_bias, n_gate)."""
        X = prep(didv, self.bias); x = (X - X.mean()).ravel()
        idx = np.clip(np.round((np.asarray(gate) / DV + 4) / STEP).astype(int), 0, len(self.nu_fine) - 1)
        out = {}
        for n, C in self.cand.items():
            y = C[:, idx]; y = (y - y.mean()).ravel()
            out[n] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        return out

    def predict(self, didv, gate):
        """dict(theta, eps, w0w1, cascade, score) of the best-correlated grid cascade."""
        sc = self.scores(didv, gate)
        best = max(sc, key=sc.get)
        r = next(r for r in self.index if r["name"] == best)
        return dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], cascade=best, score=sc[best])
