"""Test images with a known answer, so that accuracy can be measured and not only repeatability.

The material map and the fibres are drawn by the computer. Everything else is taken from a real scan: the typical
values of matrix and domains, the pixel noise (including its streaks) and the drift from line to line.
These are SIMULATED images. They test the methods, not the sample.
"""
import numpy as np
from scipy import ndimage as ndi

from methods import inpaint

# How a fibre differs from the matrix, as a fraction of the matrix value: medians over the hand-labelled PS-LDPE patches.
FIBRE_CONTRAST = dict(unload_slope=.046, load_slope=.156, load_slope_early=.052, dissipation=-.026, adhesion=-.009, ringing=.022,
                      suddenness=.032, release_time=-.004, snap_time=-.014, peak=.011)


def discs(shape, cover, radius, rng):
    out, (y, x) = np.zeros(shape, bool), np.mgrid[0:shape[0], 0:shape[1]]
    while out.mean() < cover:
        r, cy, cx = rng.uniform(*radius), rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
        out |= (y - cy) ** 2 + (x - cx) ** 2 < r ** 2
    return out


def curves(shape, cover, width, rng):
    """Gently bent lines in random directions."""
    line = np.zeros(shape, bool)
    while line.mean() * width < cover:
        p, a = rng.uniform(0, 1, 2) * shape, rng.uniform(0, np.pi)
        for _ in range(int(rng.uniform(25, 90))):
            i, j = int(p[0]), int(p[1])
            if not (0 <= i < shape[0] and 0 <= j < shape[1]):
                break
            line[i, j] = True
            a += rng.normal(0, .05)
            p = p + [np.sin(a), np.cos(a)]
    return line


def noise_from(maps, inside, rng):
    """Real deviations from the class median. Gaps are filled from other pixels of the same class."""
    n, (py, px) = {}, np.nonzero(inside)
    pick = rng.integers(0, len(py), inside.shape)
    roll = tuple(int(v) for v in rng.integers(40, 200, 2))
    for q, v in maps.items():
        if q == "curve":
            continue
        mid = np.median(v[inside])
        row = np.array([np.median(a[b]) if b.sum() > 30 else np.nan for a, b in zip(v, inside)])
        row = np.interp(np.arange(len(row)), np.flatnonzero(np.isfinite(row)), row[np.isfinite(row)])
        e = v - row[:, None]
        if q == "topo":                                                             # height is smooth: fill gaps from their surroundings
            e = inpaint(e, ~inside)
            e = e - ndi.gaussian_filter(e, 25)
        else:
            e = np.where(inside, e, e[py[pick], px[pick]])
        n[q] = (mid, np.roll(e, roll, (0, 1)), row - np.median(row))
    return n


def make(maps, labels, materials=2, fibres=0., cover=.4, radius=(8, 16), fibre_width=3.5, fibre_nm=3.9, seed=0):
    """Two independent images of the same invented sample. Returns (forward maps, backward maps, true labels, true fibres).

    maps, labels: a real scan and its segmentation (0 = matrix, 1 = domains) that supply the numbers and the noise.
    """
    rng = np.random.default_rng(seed)
    shape = labels.shape
    inner = [ndi.binary_erosion(labels == c, iterations=3) for c in (0, 1)]
    truth = np.zeros(shape, int)
    if materials > 1:
        truth[discs(shape, cover, radius, rng)] = 1
    if materials > 2:
        truth[discs(shape, .18, radius, rng) & (truth == 0)] = 2
    centre = curves(shape, fibres, fibre_width, rng) if fibres else np.zeros(shape, bool)
    centre &= ~ndi.binary_dilation(truth > 0, iterations=4)
    d = ndi.distance_transform_edt(~centre) if centre.any() else np.full(shape, 99.)
    profile = np.exp(-4 * np.log(2) * (d / fibre_width) ** 2)                       # 1 on the fibre, half at its edge
    true_fibre = (d <= fibre_width / 2) & (truth == 0)
    share = [ndi.gaussian_filter((truth == c).astype(float), 1) for c in range(3)]   # the tip blurs edges over about a pixel
    out = []
    for _ in range(2):
        m, N = {}, [noise_from(maps, i, rng) for i in inner]
        for q in N[0]:
            (m0, e0, drift), (m1, e1, _) = N[0][q], N[1][q]
            third = m0 + (m1 - m0) * (.45 if q in ("adhesion", "dissipation", "release_time", "snap_time", "base_slope") else 1.9)
            e = np.where(truth == 1, e1, e0)
            v = share[0] * m0 + share[1] * m1 + share[2] * third + e + drift[:, None]
            if q in FIBRE_CONTRAST:
                v = v + profile / .8 * FIBRE_CONTRAST[q] * abs(m0)        # the profile averages 0.8 inside the fibre
            if q == "topo":
                v = e + share[1] * (m1 - m0) + share[2] * 2 + profile * fibre_nm
                v = v - np.median(v, 1, keepdims=True)
            m[q] = v.astype(np.float32)
        # Shortened force curves: mean curve of each class plus the noise of real curves
        half = [i[::2, ::2] for i in inner]
        C = [maps["curve"][h] for h in half]
        mean = [c.mean(0) for c in C]
        pick = [rng.integers(0, len(c), half[0].shape) for c in C]
        s = [v[::2, ::2, None] for v in share]
        t2 = truth[::2, ::2, None]
        mix = s[0] * mean[0] + s[1] * mean[1] + s[2] * (mean[0] + .45 * (mean[1] - mean[0])) + profile[::2, ::2, None] * .08 * (mean[1] - mean[0])
        m["curve"] = (mix + np.where(t2 == 1, C[1][pick[1]] - mean[1], C[0][pick[0]] - mean[0])).astype(np.float32)
        out.append(m)
    return out[0], out[1], truth, true_fibre
