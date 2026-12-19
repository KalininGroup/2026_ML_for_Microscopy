"""Reference sample, timed raster trajectory, and drift-distorted AFM images.

The reference surface is analytic (pillar grating + nanoparticles + a shallow terrace step), so a
drifting tip can be evaluated at any coordinate exactly, with no interpolation artefacts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sample:
    pitch: float = 1000.0      # nm, pillar grating pitch (typical AFM calibration grating scale)
    side: float = 500.0        # nm, pillar side
    height: float = 20.0       # nm, pillar height
    edge: float = 12.0         # nm, edge width
    n_particles: int = 60
    seed: int = 7

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.px = rng.uniform(-6000, 6000, self.n_particles)
        self.py = rng.uniform(-6000, 6000, self.n_particles)
        self.ph = rng.uniform(6, 14, self.n_particles)
        self.pr = rng.uniform(25, 45, self.n_particles)

    def height_at(self, x, y):
        """Height (nm) at sample coordinates x, y (nm)."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        u = (x + 0.25 * self.pitch) % self.pitch - 0.5 * self.pitch
        v = (y + 0.25 * self.pitch) % self.pitch - 0.5 * self.pitch
        sx = 0.5 * (1 - np.tanh((np.abs(u) - self.side / 2) / self.edge))
        sy = 0.5 * (1 - np.tanh((np.abs(v) - self.side / 2) / self.edge))
        h = self.height * sx * sy
        h = h + 1.5 * 0.5 * (1 + np.tanh((0.35 * x - y + 900.0) / 20.0))   # terrace step, 1.5 nm
        for X, Y, H, R in zip(self.px, self.py, self.ph, self.pr):
            d2 = (x - X) ** 2 + (y - Y) ** 2
            h = h + H * np.exp(-d2 / (2 * R * R))
        return h


@dataclass
class Raster:
    size_nm: float = 5000.0
    pixels: int = 256
    line_time_s: float = 1.0        # trace + retrace; trace is recorded in the first half

    @property
    def frame_time_s(self):
        return self.pixels * self.line_time_s

    def coords(self):
        c = (np.arange(self.pixels) + 0.5) / self.pixels * self.size_nm - self.size_nm / 2
        return c, c  # x (fast), y (slow)

    def pixel_times(self, t0):
        """(pixels, pixels) acquisition time of each pixel for a frame starting at t0."""
        i = np.arange(self.pixels)[:, None]; j = np.arange(self.pixels)[None, :]
        return t0 + i * self.line_time_s + (j + 0.5) / self.pixels * 0.5 * self.line_time_s


def residual_at(t_query, t_grid, res):
    """Interpolate a (3, N) residual series onto arbitrary times."""
    return np.stack([np.interp(t_query, t_grid, res[k]) for k in range(res.shape[0])])


def render(sample: Sample, raster: Raster, t0, t_grid, resid, gain=None, z_offset=None, noise_nm=0.15,
           seed=0, cmd=None):
    """Image recorded by a drifting tip. Without cmd, resid (3, N) is the displacement minus any applied
    correction, interpolated to each pixel time. With cmd (3, N), resid is the TRUE displacement
    (interpolated continuously) and the correction is held fixed for each scan line at the value issued
    at the line start (causal: no later command leaks into a line). gain (N,) scales scanner motion."""
    tt = raster.pixel_times(t0)
    e = residual_at(tt, t_grid, resid)
    if cmd is not None:
        k = np.searchsorted(t_grid, t0 + np.arange(raster.pixels) * raster.line_time_s, side="right") - 1
        e = e - cmd[:, k][:, :, None]
    g = np.interp(tt, t_grid, gain) if gain is not None else 1.0
    x, y = raster.coords()
    X = g * x[None, :] - e[0]
    Y = g * y[:, None] - e[1]
    h = g * sample.height_at(X, Y) + e[2]
    if z_offset is not None:
        h = h - np.interp(tt, t_grid, z_offset)
    rng = np.random.default_rng(seed)
    return h + rng.normal(0, noise_nm, h.shape)


def reference(sample: Sample, raster: Raster):
    x, y = raster.coords()
    return sample.height_at(x[None, :], y[:, None])


def flatten(img, order=1, floor_frac=0.4):
    """AFM line-by-line polynomial flattening with feature exclusion: each line is levelled using only
    its lowest `floor_frac` of pixels (the substrate), as with a mask in Gwyddion."""
    out = np.empty_like(img)
    xx = np.linspace(-1, 1, img.shape[1])
    for i, row in enumerate(img):
        r = row - np.polyval(np.polyfit(xx, row, order), xx)
        m = r <= np.quantile(r, floor_frac)
        out[i] = row - np.polyval(np.polyfit(xx[m], row[m], order), xx)
    return out


def plane_level(img, floor_frac=0.4):
    """Global plane levelling only (no line-by-line correction): keeps height relations between lines."""
    ny, nx = img.shape
    Y, X = np.mgrid[0:ny, 0:nx] / max(nx, ny)
    A = np.c_[np.ones(img.size), X.ravel(), Y.ravel()]
    m = img.ravel() <= np.quantile(img, floor_frac)
    coef = np.linalg.lstsq(A[m], img.ravel()[m], rcond=None)[0]
    return img - (A @ coef).reshape(img.shape)


def _nominal_masks(sample: Sample, raster: Raster):
    """Masks on the nominal pixel grid: pillar tops, clean substrate, and the two sides of the terrace."""
    x, y = raster.coords(); X, Y = np.meshgrid(x, y)
    u = (X + 0.25 * sample.pitch) % sample.pitch - 0.5 * sample.pitch
    v = (Y + 0.25 * sample.pitch) % sample.pitch - 0.5 * sample.pitch
    part = np.zeros_like(X)
    for px, py, ph, pr in zip(sample.px, sample.py, sample.ph, sample.pr):
        part += ph * np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (2 * pr * pr))
    clean = part < 0.2
    top = clean & (np.abs(u) < 0.3 * sample.side) & (np.abs(v) < 0.3 * sample.side)
    sub = clean & ((np.abs(u) > 0.5 * sample.side + 4 * sample.edge) | (np.abs(v) > 0.5 * sample.side + 4 * sample.edge))
    dist = (0.35 * X - Y + 900.0) / np.hypot(1, 0.35)
    return top, sub, sub & (dist > 80) & (dist < 1200), sub & (dist < -80) & (dist > -1200)


def morphology(img, sample: Sample = None, raster: Raster = None):
    """Height fidelity measured where it matters, on the nominal pixel grid:
    pillar = per-row median(pillar tops) - median(substrate on the same row), median over rows (true 20 nm);
    terrace = median(substrate above the 1.5 nm terrace) - median(substrate below) (true 1.5 nm).
    Both fail if the image is laterally misplaced or the height is warped within the frame."""
    sample = sample or Sample(); raster = raster or Raster()
    top, sub, hi, lo = _nominal_masks(sample, raster)
    rows = [np.median(img[i][top[i]]) - np.median(img[i][sub[i]]) for i in range(img.shape[0])
            if top[i].sum() >= 5 and sub[i].sum() >= 5]
    return {"pillar_nm": float(np.median(rows)), "terrace_nm": float(np.median(img[hi]) - np.median(img[lo]))}


def step_height(img, ref=None):
    """Apparent pillar height from the image itself: median of the top 15% of pixels (pillar tops)
    minus median of the lowest 50% (substrate). ref is accepted for backward compatibility."""
    hi = img >= np.quantile(img, 0.85); lo = img <= np.quantile(img, 0.5)
    return float(np.median(img[hi]) - np.median(img[lo]))


def line_mean_sigma(sample: Sample, raster: Raster, n=40, seed=0):
    """Scatter of per-line mean heights of the topography: the 'noise' when the z-piezo line mean
    is used as a z-drift observation."""
    rng = np.random.default_rng(seed)
    x, _ = raster.coords()
    sig = []
    for _ in range(n):
        ox, oy = rng.uniform(-2000, 2000, 2)
        ys = rng.uniform(-2500, 2500, 64) + oy
        means = [sample.height_at(x + ox, np.full_like(x, yy)).mean() for yy in ys]
        sig.append(np.std(means))
    return float(np.mean(sig))
