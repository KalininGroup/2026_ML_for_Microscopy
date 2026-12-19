"""From raw counts to band contrast: direct beam, background removal, line projections.

Taken from src/kikuchi_align (pole_finder, preprocessing, bands, forward_fit) of the project, without
the parts this program does not use. Image x = column (right), y = row (down). Every function
returns a new array; the counts are never changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

DISC_RADIUS = 30.2  # px, direct-beam disc of the known frames (src/kikuchi_align/validation.py)
REACH = 135  # px, largest |rho| and zone-axis coordinate considered
THETA = np.arange(0.0, 180.0, 0.5)
RHO = np.arange(-REACH, REACH + 1.0)
EDGE = 2  # px, half distance of the finite difference across an edge
INNER, OUTER = 40.0, 130.0  # px from the direct beam, annulus in which the bands are visible
SMOOTH, SLOW = 1.5, 12.0  # px, smoothing of the image and of its slow background
HALF = 134  # px, half size of the window that is compared with the band model


def radius_map(shape, x: float, y: float) -> np.ndarray:
    rows, cols = np.indices(shape)
    return np.hypot(cols - x, rows - y)


def direct_disc(counts: np.ndarray) -> tuple[float, float, float]:
    """Centre (x, y) and equivalent radius of the bright central disc, in pixels (first estimate)."""
    mask = counts > 0.5 * np.percentile(counts, 99.9)
    rows, cols = np.nonzero(mask)
    return float(cols.mean()), float(rows.mean()), float(np.sqrt(mask.sum() / np.pi))


def disc_centre(counts: np.ndarray) -> dict:
    """Direct-beam centre and radius from a robust circle fit to the disc edge (25-36 px).

    edge_error is the median distance of the edge points from the circle.
    """
    image = gaussian_filter(counts.astype(float), 1.0)
    phi, r = np.radians(np.arange(0, 360, 2.0)), np.arange(25.0, 36.0, 0.25)
    terms = np.stack([np.cos(phi), np.sin(phi), np.ones_like(phi)], axis=1)
    centre = np.array(direct_disc(counts)[:2], float)
    for _ in range(5):
        profile = map_coordinates(image, [centre[1] + r[:, None] * np.sin(phi), centre[0] + r[:, None] * np.cos(phi)], order=1)
        edge = r[np.argmin(np.diff(gaussian_filter(profile, (3, 0)), axis=0), axis=0)] + 0.125
        fit = np.array([0.0, 0.0, np.median(edge)])
        for _ in range(30):  # Cauchy weights: bright segments beside the disc are outliers
            error = edge - terms @ fit
            weight = np.sqrt(1 / (1 + (error / 0.4) ** 2))
            fit = np.linalg.lstsq(terms * weight[:, None], edge * weight, rcond=None)[0]
        centre += fit[:2]
    return dict(x=float(centre[0]), y=float(centre[1]), radius=float(fit[2]), edge_error=float(np.median(np.abs(error))))


def remove_hot_pixels(counts: np.ndarray, threshold: float = 15.0) -> np.ndarray:
    """Replace isolated outliers by the local median, only where that median is below 10 counts."""
    local = median_filter(counts, 5)
    return np.where((local < 10) & (counts > local + threshold), local, counts).astype(float)


def band_contrast(clean: np.ndarray, centre) -> np.ndarray:
    """Band contrast between the disc and the noisy outer field, clipped to +-0.3 (NaN elsewhere).

    `clean` are counts without hot pixels. Ring mean and slow background are removed in log space.
    """
    log_image = np.log(gaussian_filter(clean, SMOOTH) + 3.0)
    radius = radius_map(clean.shape, *centre)
    valid = (radius > DISC_RADIUS + 8) & (radius < OUTER)
    ring = radius.astype(int)
    mean = np.bincount(ring[valid], log_image[valid], ring.max() + 1)
    mean /= np.maximum(np.bincount(ring[valid], minlength=ring.max() + 1), 1)
    flat = np.where(valid, log_image - mean[ring], 0.0)
    slow = gaussian_filter(flat, SLOW) / np.maximum(gaussian_filter(valid.astype(float), SLOW), 1e-6)
    contrast = np.clip(flat - slow, -0.3, 0.3)
    contrast[~valid] = np.nan
    return contrast


def edge_map(contrast: np.ndarray, centre, minimum: int = 60) -> np.ndarray:
    """Signed rise of the mean contrast along lines: [theta, rho], scaled to equal noise.

    A line is x cos(theta) + y sin(theta) = rho, measured from the direct beam. A band of width w
    has a rising edge at rho - w/2 and a falling edge at rho + w/2.
    """
    s = np.arange(-130.0, 131.0)
    valid = np.isfinite(contrast).astype(np.float32)
    filled = np.nan_to_num(contrast).astype(np.float32)
    values = np.full((len(THETA), len(RHO)), np.nan)
    length = np.zeros_like(values)
    for i, t in enumerate(np.radians(THETA)):
        cols = centre[0] + RHO[:, None] * np.cos(t) - s * np.sin(t)
        rows = centre[1] + RHO[:, None] * np.sin(t) + s * np.cos(t)
        length[i] = map_coordinates(valid, [rows, cols], order=1).sum(axis=1)
        total = map_coordinates(filled, [rows, cols], order=1).sum(axis=1)
        ok = length[i] >= minimum
        values[i, ok] = total[ok] / length[i, ok]
    rise = np.full_like(values, np.nan)
    rise[:, EDGE:-EDGE] = values[:, 2 * EDGE:] - values[:, :-2 * EDGE]
    return np.nan_to_num(rise * np.sqrt(length / 180.0))


def paired_edges(edge: np.ndarray, theta, rho, width) -> tuple[np.ndarray, np.ndarray]:
    """Strength of the rising edge at rho - w/2 and of the falling edge at rho + w/2."""
    half = np.asarray(width, float) / 2
    padded = np.vstack([edge, -edge[:1, ::-1]])  # row 180 deg: (theta + 180, rho) = (theta, -rho), sign reversed
    return _at(padded, theta, np.asarray(rho) - half), -_at(padded, theta, np.asarray(rho) + half)


def _at(padded: np.ndarray, theta, rho) -> np.ndarray:
    theta, rho = np.broadcast_arrays(np.asarray(theta, float), np.asarray(rho, float))
    turns = np.floor(theta / 180).astype(int)
    flip = np.where(turns % 2 == 0, 1.0, -1.0)
    return flip * map_coordinates(padded, [(theta - 180 * turns) / (THETA[1] - THETA[0]), flip * rho + REACH], order=1, cval=0.0)


@dataclass
class Window:
    """The annulus around the direct beam in which measurement and band model are compared.

    step = 2 keeps every second pixel, for scans that need many model images.
    """

    centre: tuple[float, float]
    step: int = 1
    origin: tuple[int, int] = field(init=False)  # image (column, row) of the window corner

    def __post_init__(self):
        self.origin = (int(round(self.centre[0])) - HALF, int(round(self.centre[1])) - HALF)
        size = 2 * HALF // self.step + 1
        cols, rows = np.meshgrid(*(np.arange(size) * self.step + o for o in self.origin))
        self.pixels = np.stack([cols, rows], axis=-1).astype(float)
        radius = np.hypot(cols - self.centre[0], rows - self.centre[1])
        self.valid = (radius > INNER) & (radius < OUTER)
        self.needed = (radius > INNER - 9) & (radius < OUTER + 9)  # pixels that the smoothing can carry into the annulus
        self._ring = (radius / self.step).astype(int)
        self._count = np.maximum(np.bincount(self._ring[self.valid], minlength=self._ring.max() + 1), 1)
        self._weight = np.maximum(gaussian_filter(self.valid.astype(float), SLOW / self.step), 1e-6)

    def cut(self, image: np.ndarray) -> np.ndarray:
        size = 2 * HALF + 1
        return image[self.origin[1]:self.origin[1] + size, self.origin[0]:self.origin[0] + size][::self.step, ::self.step]

    def flatten(self, image: np.ndarray) -> np.ndarray:
        """Ring mean and slow background removed inside the annulus; 0 outside."""
        ring, valid = self._ring, self.valid
        mean = np.bincount(ring[valid], image[valid], ring.max() + 1) / self._count
        flat = np.where(valid, image - mean[ring], 0.0)
        flat -= gaussian_filter(flat, SLOW / self.step) / self._weight
        return np.where(valid, flat, 0.0)

    def smooth(self, image: np.ndarray) -> np.ndarray:
        return gaussian_filter(image, SMOOTH / self.step)


@dataclass
class Observation:
    """One frame in the window, after the filter that the band model also passes through."""

    window: Window
    smoothed: np.ndarray  # log of the smoothed counts

    @cached_property
    def contrast(self) -> np.ndarray:
        """Log contrast, 0 outside the annulus."""
        return self.window.flatten(self.smoothed)

    @property
    def valid(self) -> np.ndarray:
        return self.window.valid

    @cached_property
    def half(self) -> "Observation":
        """The same frame at every second pixel."""
        return Observation(Window(self.window.centre, 2), self.smoothed[::2, ::2])


def observe(clean: np.ndarray, centre) -> Observation:
    """`clean` are counts without hot pixels."""
    window = Window(tuple(centre))
    return Observation(window, window.cut(np.log(gaussian_filter(clean, SMOOTH) + 3.0)))
