"""Extra procedural sample surfaces for simulated training data.

The organizers' generate_surface makes six analytic scene types, but about one public
scan in seven uses other sources (flat-topped shapes, thin DNA strands, large blobs,
real DNA images with a rough background). A network trained only on the six analytic
types false-alarms on those. The scenes here are look-alikes, not copies: random
flat-topped polygons, worm-like strands, domes, collages of them, and a rough
background. Like those sources, they are defined in pixels (the same picture at
1 and 5 nm/px) with heights in nm.

    surface = extra_surface("strands", seed=3, shape=(320, 1024))
"""

import numpy as np
from scipy.ndimage import gaussian_filter

EXTRA_KINDS = ("shapes", "strands", "blobs", "collage")


def _patch(shape, cx, cy, reach):
    """Clipped pixel window around (cx, cy), with coordinates relative to the centre."""
    ny, nx = shape
    x0, x1 = max(0, int(cx - reach)), min(nx, int(cx + reach) + 2)
    y0, y1 = max(0, int(cy - reach)), min(ny, int(cy + reach) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    return (slice(y0, y1), slice(x0, x1)), np.arange(x0, x1) - cx, (np.arange(y0, y1) - cy)[:, None]


def _polygon_distance(x, y, sides, radius, angle, star):
    """Signed distance-like value: positive inside a regular polygon (or star), in pixels."""
    theta = np.arctan2(y, x) - angle
    r = np.hypot(x, y)
    sector = np.pi / sides
    folded = np.abs((theta % (2 * sector)) - sector)          # 0 at an edge centre, sector at a corner
    if star:
        edge = radius * (0.45 + 0.55 * folded / sector)       # spikes at the corners
    else:
        edge = radius * np.cos(sector) / np.cos(folded)
    return edge - r


def add_shapes(surface, rng, count=None):
    """Flat-topped polygons, stars, discs and outlined (hollow) versions."""
    ny, nx = surface.shape
    count = int(rng.integers(6, 22)) if count is None else count
    for _ in range(count):
        radius = rng.uniform(10, 45)
        window = _patch(surface.shape, rng.uniform(0, nx), rng.uniform(0, ny), radius + 2)
        if window is None:
            continue
        where, x, y = window
        style = rng.integers(4)
        if style == 3:
            inside = radius - np.hypot(x, y) + 0 * y          # disc
        else:
            inside = _polygon_distance(x, y, int(rng.integers(3, 7)), radius, rng.uniform(0, 2 * np.pi), style == 2)
        soft = rng.uniform(0.6, 3.0)                          # edge width in pixels
        profile = np.clip(inside / soft, 0, 1)
        if rng.random() < 0.25:                               # outline only
            wall = rng.uniform(3, 8)
            profile = profile * np.clip((wall - inside) / soft + 1, 0, 1)
        height = rng.uniform(1.5, 15)
        np.maximum(surface[where], height * profile, out=surface[where])


def _stamp_path(surface, xs, ys, width, height):
    reach = int(np.ceil(3 * width)) + 1
    for cx, cy in zip(xs, ys):
        window = _patch(surface.shape, cx, cy, reach)
        if window is None:
            continue
        where, x, y = window
        np.maximum(surface[where], height * np.exp(-(x * x + y * y) / (2 * width * width)), out=surface[where])


def add_strands(surface, rng, count=None):
    """Thin worm-like strands: open chains and closed wobbly loops."""
    ny, nx = surface.shape
    count = int(rng.integers(5, 26)) if count is None else count
    for _ in range(count):
        width = rng.uniform(1.2, 5.0)
        height = rng.uniform(0.5, 2.8)
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        if rng.random() < 0.5:                                 # closed loop
            radius = rng.uniform(15, 80)
            theta = np.linspace(0, 2 * np.pi, int(2 * np.pi * radius * 1.5) + 8)
            r = np.full_like(theta, radius)
            for k in range(2, 6):
                r += radius * rng.uniform(0, 0.25) * np.cos(k * theta + rng.uniform(0, 2 * np.pi))
            xs, ys = cx + r * np.cos(theta), cy + r * np.sin(theta)
        else:                                                  # open chain with a wandering heading
            steps = int(rng.uniform(60, 500))
            heading = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, rng.uniform(0.02, 0.2), steps))
            xs, ys = cx + np.cumsum(np.cos(heading)), cy + np.cumsum(np.sin(heading))
        _stamp_path(surface, xs, ys, width, height)


def add_blobs(surface, rng, count=None):
    """Large smooth domes and rods."""
    ny, nx = surface.shape
    count = int(rng.integers(2, 9)) if count is None else count
    for _ in range(count):
        radius = rng.uniform(18, 70)
        half_length = rng.uniform(0, 120) if rng.random() < 0.4 else 0.0
        window = _patch(surface.shape, rng.uniform(0, nx), rng.uniform(0, ny), radius + half_length + 2)
        if window is None:
            continue
        where, x, y = window
        angle = rng.uniform(0, np.pi)
        along = x * np.cos(angle) + y * np.sin(angle)
        across = y * np.cos(angle) - x * np.sin(angle)
        distance = np.hypot(np.maximum(np.abs(along) - half_length, 0), across) / radius
        power = rng.uniform(0.5, 2.0)                          # 0.5 = dome, 2 = soft bump
        height = rng.uniform(4, 55)
        np.maximum(surface[where], height * np.maximum(0, 1 - distance ** 2) ** power, out=surface[where])


def add_texture(surface, rng, strength=1.0):
    """Rough background as in real AFM images: fine grain, slow undulation, row streaks."""
    ny, nx = surface.shape
    grain = gaussian_filter(rng.normal(size=(ny, nx)), rng.uniform(0.5, 4.0))
    surface += strength * rng.uniform(0.03, 0.35) * grain / (grain.std() + 1e-9)
    slow = gaussian_filter(rng.normal(size=(ny, nx)), rng.uniform(30, 120))
    surface += strength * rng.uniform(0.0, 1.0) * slow / (slow.std() + 1e-9)
    if rng.random() < 0.5:
        surface += strength * rng.uniform(0.02, 0.15) * rng.normal(size=(ny, 1))


def extra_surface(kind, *, seed, shape=(320, 1024), pixel_size_nm=1.0):
    """Float32 surface in nm; pixel_size_nm is accepted for symmetry and unused (pixel-defined)."""
    if kind not in EXTRA_KINDS:
        raise ValueError(f"kind must be one of {EXTRA_KINDS}")
    rng = np.random.default_rng(int(seed))
    surface = np.zeros(shape, dtype=np.float64)
    if kind == "shapes":
        add_shapes(surface, rng)
        if rng.random() < 0.5:
            add_texture(surface, rng, strength=0.4)
    elif kind == "strands":
        add_strands(surface, rng)
        if rng.random() < 0.3:
            add_blobs(surface, rng, count=int(rng.integers(1, 4)))
            surface = np.minimum(surface, rng.uniform(3, 12))   # bright lumps of limited height
        if rng.random() < 0.8:
            add_texture(surface, rng)
    elif kind == "blobs":
        add_blobs(surface, rng)
        if rng.random() < 0.5:
            add_texture(surface, rng, strength=0.4)
    else:
        parts = rng.permutation(3)[: int(rng.integers(2, 4))]
        for part in parts:
            (add_shapes, add_strands, add_blobs)[part](surface, rng, count=int(rng.integers(2, 9)))
        if rng.random() < 0.6:
            add_texture(surface, rng, strength=rng.uniform(0.3, 1.0))
    return surface.astype(np.float32)
