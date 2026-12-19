"""Reference height map, timed raster trajectory, drift-distorted scans and drift correction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class ScanConfig:
    size_nm: float = 1000.0     # scan field (square)
    n_px: int = 256             # pixels per line and lines per frame
    line_time: float = 0.5      # s per line (trace + retrace; only trace is recorded) -> 2 Hz
    trace_fraction: float = 0.5
    noise_nm: float = 0.15      # height noise
    margin_nm: float = 700.0    # reference canvas margin around the field (drift headroom)

    @property
    def px_nm(self) -> float:
        return self.size_nm / self.n_px

    @property
    def frame_time(self) -> float:
        return self.n_px * self.line_time


def make_reference(cfg: ScanConfig, seed: int = 0):
    """Synthetic sample on a canvas larger than the scan field: nanoparticles of several sizes,
    a monatomic-like step, and mild roughness. Returns (height map nm, canvas origin nm)."""
    rng = np.random.default_rng(seed)
    L = cfg.size_nm + 2 * cfg.margin_nm
    n = int(round(L / cfg.px_nm))
    x = (np.arange(n) + 0.5) * cfg.px_nm - cfg.margin_nm
    X, Y = np.meshgrid(x, x)
    h = gaussian_filter(rng.normal(0, 1, (n, n)), 3) * 0.6           # roughness
    h += 1.5 * (np.tanh((X + 0.3 * Y - 450) / 15) + 1) / 2           # step edge
    n_part = int(4e-5 * L * L)
    for _ in range(n_part):
        cx, cy = rng.uniform(x[0], x[-1], 2)
        r = rng.choice([12, 20, 35, 60], p=[0.45, 0.3, 0.17, 0.08]) * rng.uniform(0.8, 1.2)
        amp = r * rng.uniform(0.25, 0.45)
        h += amp * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * (r / 1.6) ** 2))
    return h, -cfg.margin_nm


def raster_times(cfg: ScanConfig, t0: float):
    """Acquisition time of every pixel (n_px x n_px), fast axis = x (columns), slow = y (rows)."""
    i = np.arange(cfg.n_px)[:, None]
    j = np.arange(cfg.n_px)[None, :]
    return t0 + i * cfg.line_time + (j + 0.5) / cfg.n_px * cfg.trace_fraction * cfg.line_time


def nominal_grid(cfg: ScanConfig):
    c = (np.arange(cfg.n_px) + 0.5) * cfg.px_nm
    return np.meshgrid(c, c)  # X (cols), Y (rows) in nm


def sample_height(ref, origin, cfg, Xs, Ys):
    """Bilinear sampling of the reference map at sample-frame coordinates (nm)."""
    cols = (Xs - origin) / cfg.px_nm - 0.5
    rows = (Ys - origin) / cfg.px_nm - 0.5
    return map_coordinates(ref, [rows, cols], order=1, mode="nearest")


def acquire(ref, origin, cfg: ScanConfig, drift_fn, t0: float, rng=None):
    """Simulate one frame. drift_fn(times) -> (..., 3) relative sample-minus-tip displacement.
    The tip at nominal (x, y) probes the sample point (x - dx, y - dy) because the sample has
    moved by +d; measured height gains +dz. Returns image, pixel times, true drift per pixel."""
    rng = rng or np.random.default_rng()
    tp = raster_times(cfg, t0)
    d = drift_fn(tp.ravel()).reshape(cfg.n_px, cfg.n_px, 3)
    X, Y = nominal_grid(cfg)
    z = sample_height(ref, origin, cfg, X - d[..., 0], Y - d[..., 1]) + d[..., 2]
    z = z + rng.normal(0, cfg.noise_nm, z.shape)
    return z, tp, d


def reference_view(ref, origin, cfg: ScanConfig, offset=(0.0, 0.0)):
    """Undistorted view of the field displaced by a constant (dx, dy) (the ideal image)."""
    X, Y = nominal_grid(cfg)
    return sample_height(ref, origin, cfg, X - offset[0], Y - offset[1])


def correct(img, cfg: ScanConfig, d_est, anchor=(0.0, 0.0)):
    """Undo a per-pixel drift estimate d_est (n x n x 3): each pixel is re-placed at the sample
    coordinate it actually probed, heights are de-drifted, and the scattered data are
    re-gridded onto the regular field (shifted by `anchor`, the lateral drift to keep).
    Pixels without support become NaN."""
    X, Y = nominal_grid(cfg)
    px = (X - d_est[..., 0] + anchor[0]).ravel()
    py = (Y - d_est[..., 1] + anchor[1]).ravel()
    vals = (img - d_est[..., 2]).ravel()
    return griddata((px, py), vals, (X, Y), method="linear")


def correct_fast(img, cfg: ScanConfig, d_est, anchor=(0.0, 0.0), n_iter=3):
    """Fast inverse-mapping correction. The pixel n that probed sample point q satisfies
    n - d(n) = q - anchor, solved by fixed-point iteration n <- q - anchor + d(n), then the
    de-drifted image is sampled at n. Out-of-field samples -> NaN."""
    X, Y = nominal_grid(cfg)
    zc = img - d_est[..., 2]
    nx, ny = X - anchor[0], Y - anchor[1]
    for _ in range(n_iter):
        rows, cols = ny / cfg.px_nm - 0.5, nx / cfg.px_nm - 0.5
        dx = map_coordinates(d_est[..., 0], [rows, cols], order=1, mode="nearest")
        dy = map_coordinates(d_est[..., 1], [rows, cols], order=1, mode="nearest")
        nx, ny = X - anchor[0] + dx, Y - anchor[1] + dy
    rows, cols = ny / cfg.px_nm - 0.5, nx / cfg.px_nm - 0.5
    out = map_coordinates(zc, [rows, cols], order=1, mode="constant", cval=np.nan)
    inside = (rows >= 0) & (rows <= cfg.n_px - 1) & (cols >= 0) & (cols <= cfg.n_px - 1)
    return np.where(inside, out, np.nan)


def line_level(img):
    """Classical z-drift removal: subtract each scan line's median."""
    return img - np.median(img, axis=1, keepdims=True)
