"""Estimate L1 from paired coordinate measurements with an independent model of one on-axis ray."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from emtwin.RaySim import _dp_segment
from design import prior_sigma
from scipy.optimize import least_squares
from design import level_one_coils as coils, lenses
elements = lenses + coils[1:]
params = [(e, k) for e in elements for k in (['z_mm', 'half_width_mm', 'gain'] if e in lenses else ['z_mm', 'gain_mT_per_unit', 'rotation_deg'])]
empty = np.empty((0, 8))

def ray(i, b, d, amp, X):
    """Run one central ray using the public dipole and round-field formats in RaySim.refresh."""
    z, g, r = X[4 + d]
    z *= 0.001
    u = g * amp * 0.001
    ang = np.deg2rad(r)
    multi = np.array([[z - 0.005, z + 0.005, 0.002, 1, u * np.cos(ang), -u * np.sin(ang), 0.0, 0.0, 8.0]])
    rounds = np.zeros((1, 16))
    if i >= 0:
        zl, w, G = X[i]
        rounds[0, :6] = (zl * 0.001, w * 0.001, b * G, 0.0, 0.0, 20.0)
    s = np.zeros(4)
    _dp_segment(z - 0.021, 1.61, s, 0.0, 0.002, np.zeros(1), 1e-10, 1e-15, 1e-13, rounds, 300000.0, empty, multi, empty)
    return s[:2] * 1000

def solve(nom, obs, mode):
    mu = np.array([nom[e][k] for e, k in params])
    sd = np.array([prior_sigma(k, nom[e]) for e, k in params])
    X0 = np.insert(mu.reshape(-1, 3), 4, [nom[coils[0]]['z_mm'], 0.1, 0.0], axis=0)

    def physical(q):
        X = X0.copy()
        X[[0, 1, 2, 3, 5, 6]] = (mu + q * sd).reshape(-1, 3)
        return X
    subset = [(int(i), b, int(d), a, np.array([x, y]), rad) for i, b, d, a, x, y, rad, *_ in obs if (mode != 'drift' or i < 0) and (mode != 'single' or d == 0 or i < 0) and (mode != 'twoB' or d != 1 or i < 0) and (mode != 'oneB' or b != 0.14)]

    def f(q, which=None):
        X = physical(q)
        res = np.zeros((len(subset), 2))
        for j, (i, b, d, a, target, rad) in enumerate(subset):
            if which is not None and (not (i == which or (d and d + 3 == which))):
                continue
            sig = np.hypot(0.00065, rad * 0.004)
            pred = ray(i, b, d, a, X)
            if mode == 'radial':
                res[j, 0] = (np.linalg.norm(pred) - np.linalg.norm(target)) / sig
            else:
                res[j] = (pred - target) / sig
        return np.r_[res.flatten(), q]

    def jac(q):
        h = 0.002
        return np.stack([(f(q + h * v, j // 3) - f(q - h * v, j // 3)) / (2 * h) for j, v in enumerate(np.eye(len(q)))], axis=1)
    q = np.zeros(len(mu))
    if mode == 'prior':
        sig = np.ones_like(q)
        chi = np.nan
    else:
        opt = least_squares(f, q, jac=jac, bounds=(-2.5, 2.5), max_nfev=50)
        q = opt.x
        sig = np.sqrt(np.diag(np.linalg.inv(opt.jac.T @ opt.jac)))
        chi = np.sqrt(np.mean(opt.fun[:-18] ** 2) * (2 if mode == 'radial' else 1))
    est = {}
    for (e, k), v, s in zip(params, mu + q * sd, sd * sig):
        est.setdefault(e, {})[k] = [v, s]
    return (est, chi, 0 if mode == 'prior' else len(subset))
