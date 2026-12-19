"""Neighborhood profiles and pairwise features for the candidate masks."""

from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sem.common import ROOT
from sem.features import normalize

DEST = ROOT / "profiles"

N = 512


def context(image):
    raw = normalize(image)
    return [raw] + [cv2.GaussianBlur(raw, (0, 0), s) for s in [0.85, 1.7, 3.6]]


def edge_samples(mask, signals, axis, coordinates=False):
    m = mask.T if axis else mask
    y, x = np.where(m[1:] != m[:-1])
    ok = (y >= 14) & (y < m.shape[0] - 15) & (x >= 14) & (x < m.shape[1] - 15)
    y, x = y[ok], x[ok]
    u = m[y, x]
    d = m[y + 1, x]
    a = np.minimum(u, d)
    b = np.maximum(u, d)
    step = np.where(d > u, 1, -1)
    at = y + (step > 0)
    # Increasing label order standardizes normal direction. No image coordinates enter the classifier.
    code = 5 * a + b
    vals = [np.full(len(y), axis), a, b, step]

    def cross(im, r):
        return im[at + step * r, x]

    for raw in signals:
        img = raw.T if axis else raw
        z = np.stack(
            [cross(img, j) for j in (-10, -6, -4, -3, -2, -1, 0, 1, 2, 3, 5, 9)]
        )
        slope = np.diff(z, axis=0)
        peak = np.max(abs(slope[2:9]), axis=0) + 1e-5
        delta = z[9] - z[2]
        scale = np.std(z, axis=0) + 0.005
        center = z[5:7].mean(0)
        mid = (z[8:11].mean(0) + z[1:4].mean(0)) * 0.5
        vals.extend(
            [
                center,
                delta,
                slope[5],
                (center - mid) / scale,
                slope[5] / peak,
                abs(slope[5]) / peak,
                np.argmax(abs(slope[2:9]), axis=0) - 3,
                (slope[6] - slope[4]) / peak,
                (2 * slope[5] - slope[4] - slope[6]) / peak,
                ((slope[3:8] * np.arange(-2, 3)[:, None]).sum(0))
                / (np.abs(slope[3:8]).sum(0) + 1e-5),
                slope[5] * np.sign(delta) / peak,
                delta / scale,
                (z[0] - mid) / scale,
                (z[-1] - mid) / scale,
            ]
        )
    # At the two sides of the transition, measure the nearest matching local contour on either side.
    for k in (1, 2, 4, 8, 12):
        offsets = []
        for side in (-1, 1):
            xx = x + side * k
            hh = m[y, xx] == u
            vv = m[y + 1, xx] == d
            vals.extend([hh, vv])
            gap = np.full(len(y), 6, np.int16)
            for g in (0, -1, 1, -2, 2, -3, 3, -4, 4):
                match = (m[y + g, xx] == u) & (m[y + g + 1, xx] == d) & (gap == 6)
                gap[match] = g
            offsets.append(gap)
        l, r = offsets
        both = (l != 6) & (r != 6)
        vals.extend(
            [
                both,
                np.where(both, (l + r) * step, 0),
                np.where(both, abs(l - r), 0),
                np.where(both, abs(l + r), 0),
                ((l == 0) | (r == 0)),
                (l == r) & both,
            ]
        )
    # Distinguish isolated edge noise from a long coherent run without measuring absolute position.
    for rad in (2, 5, 11):
        run = np.arange(-rad, rad + 1)
        h = m[y[:, None], x[:, None] + run] == u[:, None]
        v = m[y[:, None] + 1, x[:, None] + run] == d[:, None]
        z = h & v
        vals.extend(
            [
                z.mean(1),
                np.sum(z[:, 1:] != z[:, :-1], 1),
                np.mean(h, axis=1) + np.mean(v, axis=1),
                np.mean(h != v, axis=1),
                np.sum(h[:, 1:] != h[:, :-1], axis=1)
                + np.sum(v[:, 1:] != v[:, :-1], axis=1),
            ]
        )
    samples = np.column_stack(vals).astype("float32")
    if coordinates:
        # Use the midpoint of the two adjacent pixels defining the transition.
        pos = np.column_stack([y + 0.5, x])
        return samples, pos[:, ::-1] if axis else pos
    # Pool continuous profiles and contour statistics separately for each interface.
    groups = []
    for typ in [-1, 1, 2, 4, 7, 9, 14]:
        part = samples if typ == -1 else samples[code == typ]
        if len(part):
            groups.extend([part.mean(0), part.std(0)])
        else:
            groups.extend([np.zeros(samples.shape[1], "float32")] * 2)
    pooled = np.concatenate(groups)
    return samples, pooled


def features(m, signals):
    rows_, pooled = zip(*(edge_samples(m, signals, k) for k in (0, 1)))
    all_ = np.vstack(rows_)
    if len(all_):
        idx = np.linspace(0, len(all_) - 1, N).round().astype(int)
        selected = all_[idx]
    else:
        selected = np.zeros((N, all_.shape[1]), "float32")
    return np.concatenate(pooled), selected


PAIR_SAMPLES = 256


def boundary(mask, signals):
    vals, pos = zip(*(edge_samples(mask, signals, axis, True) for axis in (0, 1)))
    samples = np.vstack(vals)
    pt = np.vstack(pos)
    return samples, pt, cKDTree(pt)


def positions(a, b):
    idx = np.flatnonzero(a != b)
    if len(idx) == 0:
        return np.zeros(PAIR_SAMPLES, np.int64), False
    # Keep small but consequential classes represented alongside area-proportional sampling.
    out = [idx[np.linspace(0, len(idx) - 1, PAIR_SAMPLES // 2).round().astype(int)]]
    x = a.ravel()[idx]
    y = b.ravel()[idx]
    for k in range(1, 5):
        v = idx[(x == k) | (y == k)]
        if not len(v):
            v = idx
        out.append(v[np.linspace(0, len(v) - 1, PAIR_SAMPLES // 8).round().astype(int)])
    return np.concatenate(out), True


def paired(m, signals, edges, yy, xx):
    feat, xy, index = edges
    if len(xy) == 0:
        return np.zeros((len(yy), feat.shape[1] + 12), "float32")
    d, j = index.query(np.column_stack([yy, xx]))
    u, v = xy[j].T
    sx = u - yy
    sy = v - xx
    # The nearest contour samples supply the local SEM profile. Only relative offsets are features.
    extra = [m[yy, xx], d, sx, sy]
    for z in signals:
        before = z[yy, xx]
        center = z[np.rint(u).astype(int), np.rint(v).astype(int)]
        extra.extend([before, center - before])
    return np.column_stack([feat[j], *extra]).astype("float32")


def pairs(image, ms):
    signals = context(image)
    edges = [boundary(a, signals) for a in ms]
    data = []
    for a, b in combinations(range(len(ms)), 2):
        idx, valid = positions(ms[a], ms[b])
        yy, xx = np.unravel_index(idx, image.shape)
        block = np.stack([paired(ms[k], signals, edges[k], yy, xx) for k in [a, b]])
        if not valid:
            block.fill(0)
        data.append(block)
    return np.stack(data)
