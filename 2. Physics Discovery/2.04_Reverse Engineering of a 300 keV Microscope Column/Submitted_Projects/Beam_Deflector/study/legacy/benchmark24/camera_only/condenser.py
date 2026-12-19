"""C3 lens transfer with upstream field overlap. Independent scalar Larmor model.
The measured 70 um aperture fixes a transverse scale. Imaging commands can
change the incoming slope at that aperture by field overlap.
"""
import os, json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import least_squares
from emtwin.MicroscopeBuilder import build, load_tree
from emtwin.RaySim import RaySim, Rays, wavelength
nom = json.loads(Path(__file__).with_name('nominal.json').read_text())
C1 = nom['c1_lens']['peak_field_T_at_1']
C2 = nom['c2_lens']['peak_field_T_at_1']
C3 = np.array([734.9, 8.0, 1.0])
sd = np.array([2.0, 1.2, 0.05])
B_RHO = 1000 * 6.62607015e-34 / (1.602176634e-19 * wavelength(300000.0))

@njit(cache=True)
def glaser(z, c, w):
    u = (z - c) / w
    return (401 / (1 + u * u) - 1) / 400 if abs(u) < 20 else 0.0

@njit(cache=True)
def prop(x, t, z, end, dz, c2, c3, b):
    m = int(np.ceil((end - z) / dz))
    h = (end - z) / m
    for i in range(m):
        d = z + (i + 0.5) * h
        B = C1 * glaser(d, 537.8, 8.0) + C2 * c2 * glaser(d, 634.5, 8.0) + b * c3[2] * glaser(d, c3[0], c3[1])
        x += t * h / 2
        t -= h * (B / (2 * B_RHO)) ** 2 * x
        x += t * h / 2
    return (x, t)

@njit(cache=True)
def radius(slope, c2, c3, b, step, overlap=True):
    x, t = prop(1.0, slope, 450.0, 656.94, step, c2, c3, b if overlap else 0.0)
    x, t = prop(0.035, 0.035 * t / x, 656.94, 1100.0, step, c2, c3, b)
    x += 510.0 * t
    return abs(x) / np.sqrt(2.0)

@njit(cache=True)
def pixel_disc(sigma):
    p = 0.056
    r = np.sqrt(2) * sigma
    last = 0.0
    moment = 0.0
    n = int(np.ceil(r / p))
    for i in range(n):
        t = min(1.0, (i + 1) * p / r)
        c = 2 / np.pi * (np.arcsin(t) + t * np.sqrt(1 - t * t))
        moment += (c - last) * ((i + 0.5) * p) ** 2
        last = c
    return np.sqrt(2 * moment)
grid = [(c, b) for c in (1.0, 1.6, 1.9) for b in (0.12, 0.205)]

def solve(data, slope, gains, use_field=True, use_pixel=True):
    obs = np.array([r[7] for r in data if r[0] == 0])
    assert len(obs) == 6
    common = np.hypot(0.00035, 0.002 * obs)

    def f(q):
        v = C3 + q * sd
        vals = np.array([radius(slope, c, v, b, 0.08, use_field) * g for (c, b), g in zip(grid, gains)])
        pred = np.array([pixel_disc(r) for r in vals]) if use_pixel else np.hypot(vals, 0.056 / np.sqrt(6))
        return np.r_[(pred - obs) / common, q]

    def jac(q):
        return np.column_stack([(f(q + t) - f(q - t)) / 0.002 for t in np.eye(3) * 0.001])
    guesses = [(0, 0, 0), (0, -1, -1), (0, 1, 1), (1, 1, -1), (-1, -1, 1)]
    fits = [least_squares(f, q, jac=jac, bounds=(-2.5, 2.5), max_nfev=55) for q in guesses]
    best = min(fits, key=lambda v: v.cost)
    sig = sd * np.sqrt(np.diag(np.linalg.inv(best.jac.T @ best.jac)))
    return dict(params=(C3 + best.x * sd).tolist(), sigma=sig.tolist(), loss=2 * best.cost)
