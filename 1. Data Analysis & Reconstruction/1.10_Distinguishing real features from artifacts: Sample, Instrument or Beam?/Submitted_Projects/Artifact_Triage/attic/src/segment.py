"""Classical segmentation baselines.

Every function takes a 2-D float32 image (H, W) in [0, 1] and returns a binary
mask or an integer label image. These are the baseline to beat, and they work
without any training data.

Segmentation is the extreme imbalanced case: foreground can be < 1% of pixels.
`summarise` therefore reports object counts and foreground fraction, not pixel
accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation
from skimage.feature import peak_local_max


def threshold(img, method="otsu", fixed=0.5, invert=False):
    """Return ``(mask, threshold_value)``.

    ``invert=True`` selects dark objects on a bright background (phase
    contrast, some EM); the default selects bright objects on a dark one.
    """
    x = np.asarray(img, dtype=np.float32)

    if float(x.min()) == float(x.max()):
        return np.zeros_like(x, dtype=np.uint8), float(x.min())

    if method == "fixed":
        value = float(fixed)
    elif method == "otsu":
        value = float(filters.threshold_otsu(x))
    elif method == "li":
        value = float(filters.threshold_li(x))
    elif method == "yen":
        value = float(filters.threshold_yen(x))
    else:
        raise ValueError(f"unknown threshold method: {method!r}")

    mask = (x < value) if invert else (x > value)
    return mask.astype(np.uint8), value


def _remove_small(labels, min_area):
    """Version-proof small-object filter.

    scikit-image >= 0.26 renamed ``min_size`` to ``max_size`` (and the new
    threshold is inclusive), so try the new API first and fall back.
    """
    if min_area <= 0:
        return labels
    try:
        return morphology.remove_small_objects(labels, max_size=min_area - 1)
    except TypeError:
        return morphology.remove_small_objects(labels, min_size=min_area)


def _compact(labels):
    """Renumber labels 1..N so ``labels.max() == n_objects``."""
    labels = np.asarray(labels)
    if labels.size == 0 or labels.max() == 0:
        return labels.astype(np.int32)

    unique = np.unique(labels)
    unique = unique[unique > 0]
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    lookup[unique] = np.arange(1, unique.size + 1, dtype=np.int32)
    return lookup[labels]


def _filter_labels(labels, min_area):
    """Drop labels smaller than ``min_area`` pixels, then renumber."""
    labels = np.asarray(labels, dtype=np.int32)
    if min_area <= 0 or labels.size == 0 or labels.max() == 0:
        return labels

    counts = np.bincount(labels.ravel())
    keep = np.flatnonzero(counts >= min_area)
    keep = keep[keep > 0]
    lookup = np.zeros(counts.size, dtype=np.int32)
    lookup[keep] = np.arange(1, keep.size + 1, dtype=np.int32)
    return lookup[labels]


def clean_mask(mask, min_area=30, fill_holes=True):
    """Fill holes and drop components smaller than ``min_area``."""
    m = np.asarray(mask).astype(bool)
    if fill_holes:
        m = ndi.binary_fill_holes(m)
    if min_area > 0:
        m = _remove_small(m, min_area)
    return m.astype(np.uint8)


def label_objects(mask, min_area=30, connectivity=2):
    """Connected-component labelling with a size filter."""
    labels = measure.label(np.asarray(mask).astype(bool), connectivity=connectivity)
    return _filter_labels(labels, min_area)


def watershed_segment(
    img,
    min_distance=7,
    threshold_abs=None,
    invert=False,
    threshold_method="otsu",
    fixed=0.5,
):
    """Split touching objects with a distance-transform watershed.

    Returns an integer label image (0 = background).
    """
    x = np.asarray(img, dtype=np.float32)
    binary, _ = threshold(x, method=threshold_method, fixed=fixed, invert=invert)

    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(
        distance,
        min_distance=min_distance,
        threshold_abs=threshold_abs,
        labels=binary,
        exclude_border=False,
    )
    if len(coords) == 0:
        return np.zeros_like(binary, dtype=np.int32)

    markers = np.zeros_like(binary, dtype=np.int32)
    for index, (y, x_) in enumerate(coords, start=1):
        markers[y, x_] = index

    labels = segmentation.watershed(-distance, markers, mask=binary.astype(bool))
    return _compact(labels)


def segment(img, method="watershed", min_area=30, threshold_method="otsu", **kwargs):
    """Dispatch to a method and return an integer label image."""
    if method == "threshold":
        mask, _ = threshold(img, method=threshold_method, **kwargs)
        mask = clean_mask(mask, min_area=min_area)
        return label_objects(mask, min_area=0)

    if method == "watershed":
        labels = watershed_segment(img, threshold_method=threshold_method, **kwargs)
        return _filter_labels(labels, min_area)

    raise ValueError(f"unknown segmentation method: {method!r}")


def summarise(labels):
    """Object-level summary for logs and reports."""
    labels = np.asarray(labels)
    n_objects = int(labels.max()) if labels.size else 0
    foreground = float((labels > 0).mean()) if labels.size else 0.0
    areas = np.bincount(labels.ravel())[1:] if n_objects else np.array([])
    return {
        "n_objects": n_objects,
        "foreground_fraction": round(foreground, 5),
        "area_mean": round(float(areas.mean()), 2) if areas.size else 0.0,
        "area_median": round(float(np.median(areas)), 2) if areas.size else 0.0,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:256, 0:256]
    img = np.zeros((256, 256), dtype=np.float32)
    for cy, cx, r in [(80, 90, 14), (170, 160, 10)]:
        img += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    img = np.clip(img + rng.normal(0.0, 0.03, img.shape), 0.0, 1.0)

    labels = segment(img, method="watershed", min_area=30)
    print(summarise(labels))