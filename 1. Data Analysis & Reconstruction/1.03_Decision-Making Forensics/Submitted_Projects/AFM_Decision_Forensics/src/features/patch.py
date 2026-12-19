"""Interpretable features of a single 20×20 Amplitude2 patch."""

from collections.abc import Callable

import numpy as np
from scipy.ndimage import binary_dilation, convolve, gaussian_filter, label
from skimage.filters import sato, threshold_otsu
from skimage.morphology import closing, disk, skeletonize

# Wall pixel: Sato ridge response (σ = 1 px) above WALL_RIDGE and brightness below WALL_RATIO × local background.
WALL_RIDGE = 0.05
WALL_RATIO = 0.35
MIN_WALL_PIXELS = 5
NO_WALL_DISTANCE = 15.0  # beyond the farthest pixel from the centre (~13.4 px)

FLAT_RANGE = 0.1   # smoothed patches with a smaller 5–95 % brightness range count as one region
MIN_REGION_PIXELS = 8

_CENTER = 9.5
_RADIUS = np.hypot(*np.mgrid[:20, :20] - _CENTER)
_FREQ_Y, _FREQ_X = np.mgrid[-10:10, -10:10]
_FREQ_RADIUS = np.hypot(_FREQ_Y, _FREQ_X)
_WINDOW = np.outer(np.hanning(20), np.hanning(20))


def _components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Labelled 8-connected components of `mask`, dropping those smaller than `min_size`."""
    labels, _ = label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def wall_mask(p: np.ndarray) -> np.ndarray:
    """Pixels on thin, deep dark lines (domain walls in Amplitude2)."""
    ridge = sato(p, sigmas=[1], black_ridges=True, mode="reflect")
    ratio = p / np.maximum(closing(p, disk(4)), 1e-3)
    return _components((ridge > WALL_RIDGE) & (ratio < WALL_RATIO), MIN_WALL_PIXELS) > 0


def junction_points(walls: np.ndarray) -> np.ndarray:
    """Skeleton pixels where a wall branches (three or more skeleton neighbours)."""
    skeleton = skeletonize(walls)
    neighbours = convolve(skeleton.astype(int), np.ones((3, 3), int), mode="constant") - skeleton
    return skeleton & (neighbours >= 3)


def _gradient_magnitude(p: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(p)
    return np.hypot(gx, gy)


def _laplacian(p: np.ndarray) -> np.ndarray:
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * p[1:-1, 1:-1]


def _entropy(p: np.ndarray, bins: int = 16) -> float:
    counts, _ = np.histogram(p, bins=bins, range=(0, 1))
    probs = counts[counts > 0] / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


def _walls(p: np.ndarray) -> dict[str, float]:
    walls = wall_mask(p)
    junctions = _components(junction_points(walls), 1)
    near_walls = binary_dilation(walls)
    residual = p - gaussian_filter(p, sigma=2, mode="reflect")
    detail = residual**2
    segments = _components(walls, MIN_WALL_PIXELS)
    return {
        "wall_fraction": walls.mean(),
        "wall_center_dist": _RADIUS[walls].min() if walls.any() else NO_WALL_DISTANCE,
        "junctions": len(np.unique(junctions)) - 1,
        "wall_segments": len(np.unique(segments)) - 1,
        # Skeleton length (px) of the largest wall.
        "longest_wall": max((skeletonize(segments == k).sum() for k in np.unique(segments) if k), default=0),
        # Fine texture away from walls.
        "background_texture": residual[~near_walls].std(),
        # Share of fine detail on or next to walls.
        "wall_detail_share": detail[near_walls].sum() / max(detail.sum(), 1e-12),
    }


def _stripes(p: np.ndarray) -> dict[str, float]:
    """Strongest repeating pattern (period ≤ 10 px) in the windowed power spectrum.

    `periodicity`: share of spectral power in that frequency pair (0 = none, 1 = pure stripes).
    `stripe_angle`: direction the bands run, 0° = horizontal, 90° = vertical.
    """
    power = np.abs(np.fft.fftshift(np.fft.fft2((p - p.mean()) * _WINDOW))) ** 2
    candidates = np.where(_FREQ_RADIUS >= 2, power, 0)
    peak = np.unravel_index(candidates.argmax(), power.shape)
    ky, kx = _FREQ_Y[peak], _FREQ_X[peak]
    return {
        "periodicity": 2 * power[peak] / power[_FREQ_RADIUS >= 1].sum(),
        "stripe_angle": np.degrees(np.arctan2(-kx, -ky)) % 180,
    }


def _flatness(p: np.ndarray) -> dict[str, float]:
    coarse = gaussian_filter(p, sigma=2, mode="reflect")
    return {"coarse_std": coarse.std(), "fine_std": (p - coarse).std()}


def _composition(p: np.ndarray) -> dict[str, float]:
    smooth = gaussian_filter(p, sigma=1, mode="reflect")
    low, high = np.percentile(smooth, [5, 95])
    if high - low < FLAT_RANGE:
        n_regions = 1
    else:
        bright = smooth > threshold_otsu(smooth)
        n_regions = sum(len(np.unique(_components(m, MIN_REGION_PIXELS))) - 1 for m in (bright, ~bright))

    gy, gx = np.gradient(smooth)
    energy = gx**2 + gy**2
    jxx, jyy, jxy = (gx**2).sum(), (gy**2).sum(), (gx * gy).sum()
    return {
        "n_regions": max(n_regions, 1),
        "boundary_at_border": (energy * _RADIUS).sum() / energy.sum() / _RADIUS.mean(),
        "anisotropy": np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy),
        # Direction of lines from the same structure tensor.
        "vertical_structure": (jxx - jyy) / (jxx + jyy),  # +1 vertical, −1 horizontal lines/stripes
        "diagonal_structure": 2 * jxy / (jxx + jyy),       # +1 '/' lines, −1 '\' lines (rows point down)
    }


def _uniformity(p: np.ndarray) -> dict[str, float]:
    """How unequal local contrast is across 16 tiles of 5×5 px: low for flat or regular textures,
    high when a wall or boundary crosses only part of the patch."""
    tile_std = p.reshape(4, 5, 4, 5).std(axis=(1, 3))
    return {"local_contrast_cv": tile_std.std() / max(tile_std.mean(), 1e-6)}


GENERIC: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda p: p.mean(),
    "std": lambda p: p.std(),
    "min": lambda p: p.min(),
    "max": lambda p: p.max(),
    "contrast": lambda p: np.percentile(p, 95) - np.percentile(p, 5),
    "gradient": lambda p: _gradient_magnitude(p).mean(),
    "edge_density": lambda p: (_gradient_magnitude(p) > 0.05).mean(),
    "laplacian_var": lambda p: _laplacian(p).var(),
    "entropy": _entropy,
}

PATCH_GROUPS = {
    "generic": list(GENERIC),
    "walls": ["wall_fraction", "wall_center_dist", "junctions", "wall_segments", "longest_wall", "background_texture",
              "wall_detail_share"],
    "stripes": ["periodicity", "stripe_angle"],
    "flatness": ["coarse_std", "fine_std", "local_contrast_cv"],
    "composition": ["n_regions", "boundary_at_border", "anisotropy"],
    "direction": ["vertical_structure", "diagonal_structure"],
}


def describe(patch: np.ndarray) -> dict[str, float]:
    """All features of one patch."""
    p = np.asarray(patch, dtype=np.float64)
    generic = {name: float(f(p)) for name, f in GENERIC.items()}
    return generic | _walls(p) | _stripes(p) | _flatness(p) | _uniformity(p) | _composition(p)
