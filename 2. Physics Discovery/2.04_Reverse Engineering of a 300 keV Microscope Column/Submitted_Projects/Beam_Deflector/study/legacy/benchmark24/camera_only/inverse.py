"""L2 pilot inversion. All estimates computed strictly from public nominal geometry + camera summaries."""
from pathlib import Path
import json, csv
import numpy as np
from scipy.optimize import least_squares
from emtwin.RaySim import _dp_segment, wavelength
import design as M
mu = M.mu
sd = M.sd
root = Path('probe')
empty = np.empty((0, 8))
inc = np.asarray(json.loads(Path(__file__).with_name('launch.json').read_text())['1.0'])
sigs = np.vstack([inc, -inc]) / np.sqrt(2)

def bundle(X, i, b, d, a, bragg=False, spread=False):
    rounds = np.zeros((1, 16))
    if i >= 0:
        z, w, g = X[i]
        rounds[0, :6] = (z * 0.001, w * 0.001, b * g, 0.0, 0.0, 20.0)
    z, g, ang = X[7 + d]
    z *= 0.001
    u = g * a * 0.001
    ang = np.deg2rad(ang)
    multi = np.array([[z - 0.005, z + 0.005, 0.002, 1.0, u * np.cos(ang), -u * np.sin(ang), 0.0, 0.0, 8.0]]) if a else empty
    start = 0.8
    initial = sigs if spread else np.zeros((1, 4))
    if bragg:
        start = 0.9
        initial = initial.copy()
        initial[:, :2] += 0.1 * initial[:, 2:]
        initial[:, 2] += wavelength(300000) / 2.039e-10
    pts = []
    for s in initial:
        v = s.copy()
        _dp_segment(start, 1.61, v, 0.0, 0.002, np.zeros(1), 1e-10, 1e-15, 1e-13, rounds, 300000.0, empty, multi, empty)
        pts.append(v[:2] * 1000)
    pts = np.asarray(pts)
    c = pts.mean(axis=0)
    rad = np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1)) + 0.056 ** 2 / 6)
    return np.r_[c, rad]

def fit(obs, det, use_bragg=True, use_radii=True):
    q = np.zeros(33)
    for ro in obs[:4]:
        i, b, d, a, _, x, y, *_ = ro
        c = complex(*bundle(mu, i, b, d, a)[:2])
        z = complex(x, y) / c
        q[(7 + d) * 3 + 1] = np.clip((abs(z) - 1) / 0.1, -2.4, 2.4)
        q[(7 + d) * 3 + 2] = np.clip(np.rad2deg(np.angle(z)) / 5, -2.4, 2.4)
    base = q.copy()
    inputs = [r for r in obs if r[0] != 0]
    br = {3 + j: complex(d['x'], d['y']) for j, d in enumerate(det[4:]) if d is not None}

    def residual(q, active=None, spread=False):
        X = mu + sd * q.reshape(11, 3)
        res = []
        for i, b, d, a, _, x, y, r, *_ in inputs:
            if active is not None and active not in (i, d + 7):
                res.extend([0.0, 0.0, 0.0])
                continue
            p = bundle(X, i, b, d, a, spread=spread)
            noise = np.hypot(0.0007, 0.004 * r)
            res.extend([(p[0] - x) / noise, (p[1] - y) / noise])
            if not spread or not use_radii or i < 0:
                res.append(0.0)
            else:
                res.append((p[2] - r / 1.0011723041906193) / np.hypot(0.0007, 0.002 * r))
        if use_bragg:
            for i, spot in br.items():
                if active is not None and active != i:
                    res.extend([0.0, 0.0])
                    continue
                p = complex(*bundle(X, i, 0.21, 0, 0.0, bragg=True, spread=spread)[:2])
                dif = p - spot * 1j ** np.arange(4)
                t = dif[abs(dif).argmin()] / 0.01
                res.extend([t.real, t.imag])
        return np.r_[res, q]

    def jac(q, spread=False):
        h = 0.002
        return np.stack([(residual(q + v, j // 3, spread) - residual(q - v, j // 3, spread)) / (2 * h) for j, v in enumerate(np.eye(33) * h)], axis=1)
    fit1 = least_squares(residual, q, jac=jac, bounds=(-2.5, 2.5), max_nfev=45)
    fit2 = least_squares(lambda q: residual(q, spread=True), fit1.x, jac=lambda q: jac(q, True), bounds=(-2.5, 2.5), max_nfev=10, ftol=5e-06)
    q = fit2.x
    sig = np.sqrt(np.diag(np.linalg.inv(fit2.jac.T @ fit2.jac)))
    est = {}
    for name, x, s in zip(M.labels, mu.ravel() + sd.ravel() * q, sd.ravel() * sig):
        e, k = name.split('.')
        est.setdefault(e, {})[k] = [x, s]
    return est
