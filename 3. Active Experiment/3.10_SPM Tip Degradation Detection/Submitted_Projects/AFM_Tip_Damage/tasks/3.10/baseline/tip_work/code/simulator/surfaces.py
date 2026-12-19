"""Seeded analytic AFM ground truth. All lengths and heights are in nanometers.

The origin is sample [0, 0]. Pixel [row, col] samples (col*pitch, row*pitch).
Features are clipped at the field boundary. Raised features overlap by maximum,
etched depressions by minimum. Geometry parameters are synthetic defaults.
"""

from numbers import Integral, Real

import numpy as np


# radius (nm), half-length or loop centerline radius (nm), peak height/depth
# (nm), and mean feature count per 1024 nm square. Beads use height = radius.
_PRESETS = {
    "beads": ((12, 45), (0, 0), None, 28),
    "linear_fibers": ((3, 7), (55, 150), (1, 3), 20),
    "circular_fibers": ((3, 7), (40, 100), (1, 3), 12),
    "pores": ((15, 60), (0, 0), (5, 30), 24),
    "bacteria": ((70, 120), (80, 200), (30, 100), 3),
}
SURFACE_KINDS = (*_PRESETS, "grating")


def _stamp(surface, kind, pitch, center, radius, half_length, height, angle):
    """Render one feature on its clipped footprint, centered at physical (x, y)."""
    cx, cy = center
    reach = radius + half_length
    ny, nx = surface.shape
    x0 = max(0, int(np.floor((cx - reach) / pitch)))
    x1 = min(nx, int(np.ceil((cx + reach) / pitch)) + 1)
    y0 = max(0, int(np.floor((cy - reach) / pitch)))
    y1 = min(ny, int(np.ceil((cy + reach) / pitch)) + 1)
    x = np.arange(x0, x1) * pitch - cx
    y = np.arange(y0, y1)[:, None] * pitch - cy
    patch = surface[y0:y1, x0:x1]

    if kind in ("linear_fibers", "bacteria"):
        # Distance to a finite centerline yields rounded ends on a rod.
        along = x * np.cos(angle) + y * np.sin(angle)
        across = y * np.cos(angle) - x * np.sin(angle)
        distance = np.hypot(np.maximum(np.abs(along) - half_length, 0), across)
    elif kind == "circular_fibers":
        distance = np.abs(np.hypot(x, y) - half_length)
    else:
        distance = np.hypot(x, y)

    profile = np.maximum(0, 1 - (distance / radius) ** 2)
    if kind == "pores":
        np.minimum(patch, -height * profile, out=patch)
    else:
        np.maximum(patch, height * np.sqrt(profile), out=patch)


def generate_surface(kind, *, seed, shape=(1024, 1024), pixel_size_nm=1.0):
    """Return a float32 true_surface[ny, nx] in nm on a zero-height substrate.

    Choose a member of SURFACE_KINDS. Supply a nonnegative integer seed.
    The standard grid is 1024 square at 1 or 5 nm/px. Other positive shapes
    and isotropic pitches are accepted for geometry checks. At fixed physical
    field of view, changing the sampling pitch preserves the underlying scene.

    The grating alternates equal-width high/low terraces along x. Other kinds
    use uniformly distributed feature centers, with count proportional to field
    area (rounded, minimum one). Rerun with identical arguments and NumPy version
    to replay a scene.
    """
    if kind not in SURFACE_KINDS:
        raise ValueError(f"kind must be one of {SURFACE_KINDS}")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1
                   for n in shape)):
        raise ValueError("shape must contain two positive integers (ny, nx)")
    if (not isinstance(pixel_size_nm, Real) or isinstance(pixel_size_nm, bool)
            or not np.isfinite(pixel_size_nm) or pixel_size_nm <= 0):
        raise ValueError("pixel_size_nm must be a positive finite scalar")

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    ny, nx = map(int, shape)
    pitch = float(pixel_size_nm)
    surface = np.zeros((ny, nx), dtype=np.float32)
    if kind == "grating":
        period = rng.uniform(80, 160)
        phase = rng.uniform(0, period)
        height = rng.uniform(10, 40)
        x = np.arange(nx) * pitch
        surface[:] = height * ((x + phase) % period < period / 2)
        return surface

    radii, lengths, heights, density = _PRESETS[kind]
    width, depth = nx * pitch, ny * pitch
    count = max(1, round(density * (width / 1024) * (depth / 1024)))
    for _ in range(count):
        center = rng.uniform(0, (width, depth))
        radius = rng.uniform(*radii)
        half_length = rng.uniform(*lengths)
        height = radius if heights is None else rng.uniform(*heights)
        angle = rng.uniform(0, np.pi)
        _stamp(surface, kind, pitch, center, radius, half_length, height, angle)
    return surface
