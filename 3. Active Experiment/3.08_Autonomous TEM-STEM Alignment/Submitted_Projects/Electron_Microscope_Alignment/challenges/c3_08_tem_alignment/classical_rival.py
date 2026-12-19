"""The simple rival of submission.py, as a file for the official scorer: a classical method for the corrector (no training, no model of the film) and the organisers' example for TEM focus.

Corrector. In a small patch of a Ronchigram the film appears magnified by H, the matrix of second derivatives of the aberration function at that angle. Amorphous carbon has no direction
of its own, so the width of the patch's spectrum (its 2 x 2 covariance) grows as H^2. The ten aberrations are fitted to these widths, over all patches of 16 images at known focus steps;
the knobs are set, and this is repeated with smaller focus steps: 5 rounds, 80 images (ROUNDS=9 in the environment: 144 images). The idea of reading aberrations from pieces of the Ronchigram is published (Sawada et al. 2008,
with the autocorrelation; Akima and Yoshida 2014, with series of focus steps); this code is ours, not theirs. Its settings were chosen on cases 7301-7306."""
import importlib.util
import math
import os
from pathlib import Path

import numpy as np

AP, W, N = .045, 256, 32      # aperture (rad), pixels of the image, pixels of a patch
FIRST = (-350, -300, -250, -200, -150, -100, -50, -25, 25, 50, 100, 150, 200, 250, 300, 350)      # focus steps (nm), first round
LATER = (-200, -150, -100, -75, -50, -35, -20, -10, 10, 20, 35, 50, 75, 100, 150, 200)            # the later rounds
ROUNDS = int(os.environ.get("ROUNDS", 5))      # 9 use nearly the whole budget of 150 images
SCALE = np.array([40, 60, 118, 118, 2520, 2520, 2520, 2520, 15, 15.])      # C1 nm, C3 um, A1 nm (x, y), B2 nm, A2 nm, A3 um: size of the hidden values


def _polar(x, y, n): return math.hypot(x, y), math.degrees(math.atan2(y, x)) / n


def _apply(tem, p):
    c1, c3, *v = [-float(a) for a in p]
    tem.set(defocus_nm=c1); tem.aberrations(Cs_um=c3, A1=_polar(v[0], v[1], 2), B2=_polar(v[2], v[3], 1), A2=_polar(v[4], v[5], 3), A3=_polar(v[6], v[7], 4))


def _path(x, y):
    """Path difference (A) of one unit of each of the ten numbers at the angles x, y."""
    r2 = x * x + y * y; f = np.arctan2(y, x); r3, r4 = r2 ** 1.5, r2 ** 2
    return np.stack([5 * r2, .25e4 * r4, 5 * r2 * np.cos(2 * f), 5 * r2 * np.sin(2 * f), 10 * r3 * np.cos(f), 10 * r3 * np.sin(f), 10 / 3 * r3 * np.cos(3 * f), 10 / 3 * r3 * np.sin(3 * f), .25e4 * r4 * np.cos(4 * f), .25e4 * r4 * np.sin(4 * f)])


def _curvature(x, y, h=1e-4):
    """Second derivatives (xx, xy, yy) of _path."""
    z = _path(x, y); p = lambda a, b: _path(x + a * h, y + b * h)
    return np.stack([(p(1, 0) + p(-1, 0) - 2 * z) / h ** 2, (p(1, 1) - p(1, -1) - p(-1, 1) + p(-1, -1)) / (4 * h * h), (p(0, 1) + p(0, -1) - 2 * z) / h ** 2], -1)


def measure(tem, steps, at=0.):
    """The ten aberrations, from one image at each focus step around the knob value `at`."""
    from scipy.optimize import least_squares
    u = ((np.arange(W) + .5) / W * 2 - 1) * AP * 1.08; du = u[1] - u[0]; images = []; h = N // 2
    for o in steps: tem.set(defocus_nm=at + o); images.append(np.asarray(tem.acquire().arrays["pattern"], float))
    win = np.outer(np.hanning(N), np.hanning(N)); f = np.fft.fftfreq(N, du); fy, fx = np.meshgrid(f, f, indexing="ij"); where, width = [], []
    for i in range(h, W - h + 1, h):
        for j in range(h, W - h + 1, h):
            if math.hypot(u[i], u[j]) + h * du * 1.2 >= AP: continue
            for o, im in zip(steps, images):
                q = im[i - h:i + h, j - h:j + h]; s = np.abs(np.fft.fft2((q - np.average(q, weights=win)) * win)) ** 2; s /= s.sum()
                where.append((u[j], u[i], o)); width.append([(s * fx * fx).sum(), (s * fx * fy).sum(), (s * fy * fy).sum()])
    where, width = np.array(where), np.array(width); B = _curvature(where[:, 0], where[:, 1]); total = width[:, 0] + width[:, 2]; mid = np.median(total); w = 1 / (total + .1 * mid)[:, None]

    def model(z):      # width = c H^2 + floor, which saturates where the detail is finer than the pixels
        a, b, d = (np.tensordot(z[:10] * SCALE, B, 1) + where[:, 2:] * 10 * np.array([1, 0, 1])).T; c, floor, top = np.exp(z[10:])
        C = np.stack([c * (a * a + b * b) + floor, c * b * (a + d), c * (b * b + d * d) + floor], -1); return C / (1 + (C[:, 0] + C[:, 2]) / top)[:, None]
    best, g = None, np.random.default_rng(0)
    for t in range(40):      # 40 starts: zero, then random ones
        z = np.r_[g.uniform(-.8, .8, 10) * (t > 0), math.log(mid / 2 / 1500 ** 2), math.log(mid * .02), math.log(mid * 3)]
        r = least_squares(lambda z: ((model(z) - width) * w).ravel(), z, loss="soft_l1", f_scale=.2, max_nfev=80)
        if best is None or r.cost < best.cost: best = r
    return best.x[:10] * SCALE


def align(tem, task):
    if task["id"] != "corrector-ronch":
        spec = importlib.util.spec_from_file_location("base", Path(__file__).resolve().parent / "tem_focus.py"); base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
        return base.align(tem, task)
    tem.aberrations(Cs_um=0); p = np.zeros(10)
    for k in range(ROUNDS): p = p + measure(tem, LATER if k else FIRST, -p[0]); _apply(tem, p)
