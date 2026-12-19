"""Exploratory Aux4/Aux5 candidates and a translation-only correspondence check."""

from itertools import product

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
from skimage.feature import peak_local_max
from skimage.filters import sobel
from skimage.measure import label
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed

from .threshold_methods import threshold_segmentation


NOMINAL = (0, 0.0)
PREPROCESSING = tuple(product((0, 1), (0.0, 0.75, 1.5)))
TRANSLATIONS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2))


def _shift(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    return ndi.shift(image, (dy, dx), order=0, mode="nearest")


def _correlation(first: np.ndarray, second: np.ndarray, *, absolute: bool) -> float:
    a = first.ravel() - first.mean()
    b = second.ravel() - second.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if not denominator:
        return float("nan")
    value = float(np.dot(a, b) / denominator)
    return abs(value) if absolute else value


def translation_scores(aux4: np.ndarray, aux5: np.ndarray, radius: int = 8) -> list[dict]:
    """Score integer shifts applied to Aux5 on a common interior at every shift."""
    if aux4.ndim != 2 or aux4.shape != aux5.shape or not 0 < 2 * radius < min(aux4.shape):
        raise ValueError("A common 2D image shape and a valid translation radius are required")
    rank = [ndi.gaussian_filter(rankdata(image, axis=None).reshape(image.shape), 1.0) for image in (aux4, aux5)]
    gradient = [sobel(image) for image in rank]
    h, w = aux4.shape
    yr, xr = radius, radius
    ym, xm = h // 2, w // 2
    tiles = {
        "whole_interior": (yr, h - yr, xr, w - xr),
        "upper_left": (yr, ym, xr, xm),
        "upper_right": (yr, ym, xm, w - xr),
        "lower_left": (ym, h - yr, xr, xm),
        "lower_right": (ym, h - yr, xm, w - xr),
    }
    rows = []
    for metric, arrays in (("absolute_rank_correlation", rank), ("gradient_correlation", gradient)):
        first, second = arrays
        for tile, (y0, y1, x0, x1) in tiles.items():
            fixed = first[y0:y1, x0:x1]
            for dy, dx in product(range(-radius, radius + 1), repeat=2):
                moving = second[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
                score = _correlation(fixed, moving, absolute=metric == "absolute_rank_correlation")
                rows.append(dict(metric=metric, tile=tile, dy=dy, dx=dx, score=score))
    return rows


def preprocess(image: np.ndarray, clip: int, sigma: float) -> np.ndarray:
    low, high = np.percentile(image, (clip, 100 - clip))
    if high == low:
        return np.zeros(image.shape, dtype=np.float32)
    scaled = np.clip((image.astype(np.float32) - low) / (high - low), 0, 1).astype(np.float32)
    return ndi.gaussian_filter(scaled, sigma) if sigma else scaled


def _edge(image: np.ndarray) -> np.ndarray:
    edge = sobel(image)
    scale = np.percentile(edge, 95)
    return np.clip(edge / scale, 0, 1) if scale > 0 else edge


def segment_pair(
    aux4: np.ndarray,
    aux5: np.ndarray,
    threshold_options: dict,
    marker_distance: int,
    *,
    dy: int = 0,
    dx: int = 0,
) -> dict[str, np.ndarray]:
    """Fuse the stored scalar codes without assigning them physical units."""
    shifted_phase = _shift(aux5, dy, dx)
    mask4, _ = threshold_segmentation(aux4, **threshold_options)
    mask5, _ = threshold_segmentation(shifted_phase, **threshold_options)
    min_area = threshold_options["min_area"]
    consensus = remove_small_objects(mask4 & mask5, max_size=min_area - 1)

    support = mask4 | mask5
    distance = ndi.distance_transform_edt(support)
    peaks = peak_local_max(distance, labels=support, min_distance=marker_distance, exclude_border=False)
    marker_mask = np.zeros_like(support)
    marker_mask[tuple(peaks.T)] = True
    markers = label(marker_mask, connectivity=1)
    edge4, edge5 = _edge(aux4), _edge(shifted_phase)
    gate = 0.25 + 0.75 * aux4

    def partition(relief: np.ndarray) -> np.ndarray:
        labels = watershed(relief, markers, mask=support)
        sizes = np.bincount(labels.ravel())
        return np.where(sizes[labels] >= min_area, labels, 0)

    return {
        "consensus": consensus,
        "equal_edge": partition((edge4 + edge5) / 2),
        "amplitude_gated_edge": partition(edge4 + gate / (1 + gate) * (edge5 - edge4)),
    }
