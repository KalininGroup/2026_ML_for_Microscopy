"""Procedural specimens with EXACT ground truth, one per challenge.

These are cartoons of the real specimens (sizes are guesses from the briefs, not the
server's designs). Their job is to give locate/measure a known answer offline:
    scene.targets[challenge_id] = {"x", "y": stage metres that centre the target, "value": SI truth}
Use fixtures (recorded sandbox frames) for realism; use these for exact error numbers.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
from scipy import ndimage

from microscopy.instrument.scene import Layer, Scene, world_to_stage

BG, FG = 0.25, 0.65
RIM = 0.6  # rim brightness on top of a feature, relative to the feature (inner side of each edge)
COARSE_PIXEL = 1.0e-6
COARSE_HALF = 0.7e-3  # coarse layer covers +/- this (stage range is +/- 0.6 mm)


def _grid(n: int, pixel: float) -> tuple[np.ndarray, np.ndarray]:
    a = (np.arange(n) - (n - 1) / 2) * pixel
    return np.meshgrid(a, a)


def _soft(d: np.ndarray, pixel: float) -> np.ndarray:
    """Antialiased inside(d<0) indicator."""
    return np.clip(0.5 - d / pixel, 0.0, 1.0)


def _bands(x: np.ndarray, y: np.ndarray, pixel: float, edges: list[tuple[float, float]], half_len: float) -> np.ndarray:
    """Vertical bands given as (left, right) x-edges, length 2*half_len in y."""
    out = np.zeros_like(x)
    for lo, hi in edges:
        d = np.maximum(np.maximum(lo - x, x - hi), np.abs(y) - half_len)
        out = np.maximum(out, _soft(d, pixel))
    return out


def _pattern(cid: str, rng: np.random.Generator) -> tuple[np.ndarray, float, float]:
    """(mask in [0,1], pixel [m], truth value) for one challenge's target region."""
    j = lambda lo, hi: float(rng.uniform(lo, hi))
    q = cid.removeprefix("um-")
    if q in ("mems-width", "mems-pitch", "mems-gap", "tilt-height"):
        w, g1, g2 = j(2.0e-6, 3.0e-6), j(1.5e-6, 2.5e-6), j(3.5e-6, 5e-6)
        pixel = min(w, g1) / 12
        n = 1400
        x, y = _grid(n, pixel)
        edges, pos = [], -n * pixel / 2 + 4e-6
        while pos + w < n * pixel / 2 - 4e-6:  # moving, g1, fixed, g2, moving, ...
            edges.append((pos, pos + w))
            pos += w + (g1 if len(edges) % 2 else g2)
        mask = _bands(x, y, pixel, edges, 0.35 * n * pixel)
        value = {"mems-width": w, "mems-pitch": 2 * w + g1 + g2, "mems-gap": g1}.get(q)
        if q == "tilt-height":  # cartoon: sidewall seen at the start tilt (0.502 rad) as a band next to each finger
            h = j(10e-6, 20e-6)
            side = h * math.sin(0.502395556013)
            mask = np.maximum(mask, 0.6 * _bands(x, y, pixel, [(hi, hi + side) for _, hi in edges[::3]], 0.35 * n * pixel))
            value = h
        return mask, pixel, value
    if q in ("pic-grating-pitch", "pic-grating-duty"):
        p, duty = j(0.55e-6, 0.70e-6), j(0.40, 0.60)
        pixel = p * duty / 10
        n = 1600
        x, y = _grid(n, pixel)
        k = np.arange(-12, 13)
        mask = _bands(x, y, pixel, [(c - duty * p / 2, c + duty * p / 2) for c in k * p], 6e-6)
        return mask, pixel, p if q == "pic-grating-pitch" else duty
    if q == "pic-spiral-pitch":
        p = j(2e-6, 4e-6)
        pixel = p / 12
        n = 1600
        x, y = _grid(n, pixel)
        r, th = np.hypot(x, y), np.arctan2(y, x)
        s = (r - p * th / (2 * np.pi)) % p  # Archimedean spiral, pitch p
        mask = 0.5 * _soft(np.abs(s - p / 2) - p / 5, pixel) * (r < 0.45 * n * pixel)
        heater = _bands(x, y, pixel, [(-0.3 * n * pixel, 0.3 * n * pixel)], 0.05 * n * pixel)
        return np.maximum(mask, 0.8 * heater), pixel, p
    if q == "pic-cladding":
        a, b = j(1.5e-6, 3e-6), j(0.6e-6, 1.2e-6)
        pixel = b / 12
        n = 1000
        x, y = _grid(n, pixel)
        mask = 0.6 * _bands(x, y, pixel, [(-a, 0.0)], 20e-6) + _bands(x, y, pixel, [(1e-6, 1e-6 + b)], 20e-6)
        return np.clip(mask, 0, 1), pixel, a / b
    if q == "asic-pad":
        s = j(50e-6, 90e-6)
        pixel = s / 300
        n = 600
        x, y = _grid(n, pixel)
        return _soft(np.maximum(np.abs(x), np.abs(y)) - s / 2, pixel), pixel, s
    if q.startswith("asic-m") and q.endswith("-width"):
        widths = [j(0.45e-6, 0.6e-6), j(0.7e-6, 0.9e-6), j(1.1e-6, 1.4e-6), j(1.8e-6, 2.3e-6)]
        pixel = widths[0] / 10
        n = 1400
        x, y = _grid(n, pixel)
        edges, pos = [], -12e-6
        for w in widths:  # M1..M4 left to right
            edges.append((pos, pos + w))
            pos += w + 4e-6
        level = int(q[len("asic-m")]) - 1
        return _bands(x, y, pixel, edges, 15e-6), pixel, widths[level]
    if q == "lens-diameter":
        d = j(40e-6, 80e-6)
        pixel = d / 400
        n = 600
        x, y = _grid(n, pixel)
        tex = 0.5 + 0.5 * (np.sin(x / 0.5e-6) * np.sin(y / 0.5e-6) > 0)
        return _soft(np.hypot(x, y) - d / 2, pixel) * tex, pixel, d
    if q in ("lens-period", "lens-pillar-diameter"):
        period = j(0.45e-6, 0.8e-6)
        dia = period * j(0.35, 0.6)
        pixel = dia / 10
        n = 1400
        x, y = _grid(n, pixel)
        # distance to the nearest lattice node (periodic), clipped to a 21x21 field
        dx = (x + period / 2) % period - period / 2
        dy = (y + period / 2) % period - period / 2
        mask = _soft(np.hypot(dx, dy) - dia / 2, pixel) * (np.maximum(np.abs(x), np.abs(y)) < 10.5 * period)
        return mask, pixel, period if q == "lens-period" else dia
    raise KeyError(cid)


def _edge_glow(img: np.ndarray) -> np.ndarray:
    """SEM edge effect: a bright rim just INSIDE each feature's edge, as on live frames (measure/comb.py takes the
    rim's outer side as the edge). Nothing is added outside a feature, so the drawn outline stays where the truth is.
    The old version added the glow everywhere and clipped at 1, so it only showed outside and widened every feature
    by about one layer pixel: +8 to +10 % on widths, diameters and duty, -9 % on gaps.
    """
    g = ndimage.gaussian_gradient_magnitude(img, 1.0)
    return img * (1.0 + RIM * g / (g.max() + 1e-9))


def synthetic_scene(challenge_id: str, seed: int) -> Scene:
    rng = np.random.default_rng([zlib.crc32(challenge_id.encode()), seed])
    mask, pixel, value = _pattern(challenge_id, rng)
    fine = (BG + (FG - BG) * _edge_glow(mask)).astype(np.float32)
    wx, wy = float(rng.uniform(-4e-4, 4e-4)), float(rng.uniform(-4e-4, 4e-4))

    # coarse layer: whole stage at 1 um/px, the target region downsampled into it, plus dust distractors
    n = int(2 * COARSE_HALF / COARSE_PIXEL)
    coarse = np.full((n, n), BG, np.float32)
    small = ndimage.zoom(ndimage.gaussian_filter(fine, 0.5 * COARSE_PIXEL / pixel), pixel / COARSE_PIXEL, order=1)
    r0 = int((wy + COARSE_HALF) / COARSE_PIXEL - small.shape[0] / 2)
    c0 = int((wx + COARSE_HALF) / COARSE_PIXEL - small.shape[1] / 2)
    rs, cs = slice(max(r0, 0), min(r0 + small.shape[0], n)), slice(max(c0, 0), min(c0 + small.shape[1], n))
    coarse[rs, cs] = small[rs.start - r0 : rs.stop - r0, cs.start - c0 : cs.stop - c0]
    for _ in range(40):
        cy, cx, rr = rng.integers(0, n), rng.integers(0, n), rng.uniform(2, 12)
        yy, xx = np.ogrid[-cy : n - cy, -cx : n - cx]
        coarse[(yy * yy + xx * xx) < rr * rr] = 0.9

    tx, ty = world_to_stage(wx, wy)
    truth = {"focus_offset": float(rng.uniform(-3e-4, 3e-4)), "stigX": float(rng.uniform(-0.3, 0.3)),
             "stigY": float(rng.uniform(-0.3, 0.3)), "gtX": float(rng.uniform(-0.3, 0.3)),
             "gtY": float(rng.uniform(-0.3, 0.3)), "gsX": float(rng.uniform(-0.3, 0.3)),
             "gsY": float(rng.uniform(-0.3, 0.3)), "apX": float(rng.uniform(-0.3, 0.3)),
             "apY": float(rng.uniform(-0.3, 0.3)), "scX": float(rng.uniform(-0.3, 0.3)),
             "scY": float(rng.uniform(-0.3, 0.3))}
    return Scene(
        name=f"synthetic:{challenge_id}",
        layers=[Layer(coarse, COARSE_PIXEL, (0.0, 0.0)), Layer(fine, pixel, (wx, wy))],
        truth=truth,
        targets={challenge_id: {"x": tx, "y": ty, "value": float(value)}},
        background=BG,
    )
