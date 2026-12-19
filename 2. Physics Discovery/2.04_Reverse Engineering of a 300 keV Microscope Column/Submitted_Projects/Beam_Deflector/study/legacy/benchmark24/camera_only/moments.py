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

def ray(i, b, d, amp, X, initial):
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
    s = initial.copy()
    _dp_segment(0.8, 1.61, s, 0.0, 0.002, np.zeros(1), 1e-10, 1e-15, 1e-13, rounds, 300000.0, empty, multi, empty)
    return s[:2] * 1000
inc = json.loads(Path(__file__).with_name('launch.json').read_text())

def predict(i, b, d, a, X, c2=1.0, binning=4):
    beam = np.asarray(inc[str(float(c2))]) / np.sqrt(2)
    pts = np.array([ray(i, b, d, a, X, v) for v in np.concatenate([beam, -beam])])
    center = pts.mean(axis=0)
    rms = np.sqrt(((pts - center) ** 2).sum() / 4 + (binning * 0.014) ** 2 / 6)
    return np.r_[center, rms]
