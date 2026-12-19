"""Synthetic micrographs with known ground truth, used to test the measurements.

A band is drawn the way the basal lamina looks in the TEM images of this project: a mid-grey strip bounded
on both sides by a thin dark line (the neighbouring cell membranes), in noisy brighter surroundings. Its
thickness, gaps, deposits and so on are set by the caller, so the analysis can be checked against numbers
that are known exactly. These pictures test the geometry and the bookkeeping. They are far cleaner than
real tissue and say nothing about how well membranes are *found* in real images.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


@dataclass
class Band:
    yx_nm: np.ndarray                       # (N, 2) centre line in nm, densely sampled
    thickness_nm: float | np.ndarray = 100.0  # scalar, or one value per centre-line point
    membranes: tuple = (True, True)         # dark line on the left / right side
    brush_nm: float = 80.0                  # width of the "annotation" drawn over it
    gaps_nm: list = field(default_factory=list)        # (s0, s1): the band is absent from the image
    unpainted_nm: list = field(default_factory=list)   # (s0, s1): band present but not annotated
    deposits: list = field(default_factory=list)       # (s, diameter_nm)
    layered: bool = False                   # lucent layer next to each membrane, darker core
    rara_nm: float = 22.0
    inner_line: list = field(default_factory=list)     # (s0, s1): an extra dark line inside the band


def line(p0, p1, step_nm=1.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = int(np.hypot(*(p1 - p0)) / step_nm) + 1
    return np.linspace(p0, p1, n)


def polyline(points, step_nm=1.0, round_nm=0.0):
    pts = np.vstack([line(a, b, step_nm)[:-1] for a, b in zip(points[:-1], points[1:])] + [np.asarray(points[-1], float)])
    if round_nm > 0:
        pts = ndi.gaussian_filter1d(pts, round_nm / step_nm, axis=0, mode="nearest")
    return pts


def arc_length(yx):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(yx, axis=0).T))])


def render(shape, px_nm, bands: list[Band], noise=9.0, seed=0, background=165.0, band_grey=135.0,
           membrane_grey=85.0, membrane_nm=9.0, blur_nm=4.0):
    """Returns (image uint8, mask bool)."""
    rng = np.random.default_rng(seed)
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    pix = np.stack([yy.ravel(), xx.ravel()], 1) * px_nm
    img = np.full(H * W, background, np.float32)
    # slow, mild shading so the background is not perfectly flat
    shade = ndi.gaussian_filter(rng.normal(0, 1, (H, W)), 60.0 / px_nm * 4) * 60.0
    mask = np.zeros(H * W, bool)
    for band in bands:
        c = np.asarray(band.yx_nm, float)
        s = arc_length(c)
        tang = np.gradient(c, axis=0)
        tang /= np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)[:, None]
        normal = np.stack([-tang[:, 1], tang[:, 0]], 1)
        th = np.broadcast_to(np.asarray(band.thickness_nm, float), (len(c),)).copy()
        tree = cKDTree(c)
        reach = float(th.max()) / 2 + max(band.brush_nm, 60.0)
        near = np.nonzero(tree.query(pix, distance_upper_bound=reach + 5.0)[0] < np.inf)[0]
        dist, idx = tree.query(pix[near])
        signed = np.einsum("ij,ij->i", pix[near] - c[idx], normal[idx])
        half = th[idx] / 2
        si = s[idx]
        ended = (idx == 0) | (idx == len(c) - 1)             # beyond the ends of the centre line
        present = ~ended
        for a, b in band.gaps_nm:
            present &= ~((si >= a) & (si <= b))
        a_d = np.abs(signed)
        val = img[near].copy()
        inside = present & (a_d <= half)
        grey = np.full(len(near), band_grey, np.float32)
        if band.layered:
            edge = half - a_d                                  # distance in from the membrane
            lucent = np.exp(-0.5 * ((edge - band.rara_nm / 2) / (band.rara_nm / 3.2)) ** 2)
            core = half - band.rara_nm
            grey = band_grey + 18.0 * lucent - 12.0 * (a_d < np.maximum(core, 0)).astype(np.float32)
        val[inside] = grey[inside]
        for side, on in ((-1, band.membranes[0]), (1, band.membranes[1])):
            if not on:
                continue
            m = present & (np.abs(signed - side * half) <= membrane_nm / 2)
            val[m] = membrane_grey
        for a, b in band.inner_line:
            m = present & (si >= a) & (si <= b) & (a_d <= membrane_nm / 2)
            val[m] = membrane_grey
        for sd, diam in band.deposits:
            j = int(np.argmin(np.abs(s - sd)))
            m = np.hypot(*(pix[near] - c[j]).T) <= diam / 2
            val[m] = 45.0
        img[near] = val
        painted = (a_d <= band.brush_nm / 2) & present
        for a, b in band.unpainted_nm:
            painted &= ~((si >= a) & (si <= b))
        mask[near] |= painted
    img = img.reshape(H, W) + shade
    img = ndi.gaussian_filter(img, blur_nm / px_nm)
    img = img + rng.normal(0, noise, (H, W))
    return np.clip(img, 0, 255).astype(np.uint8), mask.reshape(H, W)


def demo_scene(px_nm=4.0, seed=1):
    """One picture that contains every pattern the program flags. Returns (image, mask, truth dict)."""
    H, W = 900, 1500
    ext = W * px_nm
    bands = []
    # 1: a long membrane with a thickened and a thinned stretch, a gap, a deposit and a reduplicated stretch
    c1 = line((700, 150), (700, ext - 150))
    s1 = arc_length(c1)
    th = np.full(len(c1), 100.0)
    th[(s1 > 900) & (s1 < 1500)] = 190.0
    th[(s1 > 2300) & (s1 < 2800)] = 48.0
    th = ndi.gaussian_filter1d(th, 25.0)
    bands.append(Band(c1, th, gaps_nm=[(3400, 3750)], deposits=[(4400, 70)], inner_line=[(4900, 5400)]))
    # 2: a side branch leaving membrane 1
    bands.append(Band(line((700, 1900), (1300, 2350)), 100.0))
    # 3: three parallel layers
    for k in range(3):
        bands.append(Band(line((1700 + 230 * k, 300), (1700 + 230 * k, 2600)), 90.0))
    # 4: a folded membrane
    fold = polyline([(2900, 300), (2900, 1500), (2550, 1650), (2900, 1800), (2900, 3200)], round_nm=40.0)
    bands.append(Band(fold, 100.0))
    # 5: a membrane with visible lamina rara / densa
    bands.append(Band(line((3300, 300), (3300, 3200)), 120.0, layered=True))
    # 6: two ordinary parallel layers (must NOT be flagged as multilamination)
    for k in range(2):
        bands.append(Band(line((1750 + 230 * k, 3400), (1750 + 230 * k, 5600)), 90.0))
    img, mask = render((H, W), px_nm, bands, seed=seed)
    truth = {"thickness_nm": 100.0, "thick": (900, 1500, 190.0), "thin": (2300, 2800, 48.0), "gap": (3400, 3750),
             "deposit_s": 4400, "redup": (4900, 5400), "rara_nm": 22.0}
    return img, mask, truth
