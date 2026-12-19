"""Forward map and central differences of the current model."""
import numpy as np
from . import l3_current as L
from .fast_omega import FastOmega
from ..design import NOMINAL, prior_sigma

class Model:
    def __init__(self):
        self.fo = FastOmega()
        self.keys = L.KEYS
        nom = NOMINAL
        self.base = np.array([self.fo.base[k] for k in self.keys])
        self.prior = np.array([prior_sigma(k[1], nom[k[0]]) for k in self.keys])

    def theta(self, u):
        return {k: b + ui * p for k, b, ui, p in zip(self.keys, self.base, u, self.prior)}

    def pred(self, u, des):
        S = np.vstack([[1, 1, 1, 1, 1, 1], des])
        lo = self.fo.log_omega(self.theta(u), S)
        return lo[1:] - lo[0]


def jac_pred(model, u, des, h=1e-4):
    """Central differences in prior units (model rounding ~1e-13, curvature O(1): error ~1e-8)."""
    cols = []
    for i in range(len(u)):
        e = np.zeros(len(u)); e[i] = h
        cols.append((model.pred(u + e, des) - model.pred(u - e, des)) / (2 * h))
    return np.array(cols).T
