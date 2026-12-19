"""Per-object measurements and dataset-level summaries.

Turns an integer label image into the numbers a microscopist actually asks
for: how many objects, how big, how elongated, how densely packed, and how
bright each one is.

The output is a plain dict of NumPy arrays (skimage's ``regionprops_table``),
so the core functions need only numpy/scipy/scikit-image. CSV export is
optional and imports pandas lazily.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from skimage import measure


def _property_names(first, with_intensity=False):
    """Use the current scikit-image names, fall back to the old aliases."""
    names = [
        "label",
        "area",
        "centroid",
        "eccentricity",
        "solidity",
        "perimeter",
        "orientation",
    ]
    if hasattr(first, "axis_major_length"):
        names += ["axis_major_length", "axis_minor_length", "equivalent_diameter_area"]
    else:
        names += ["major_axis_length", "minor_axis_length", "equivalent_diameter"]
    if with_intensity:
        names += ["intensity_mean", "intensity_max", "intensity_min"]
    return names


def measure_objects(labels, image=None, min_area=0, properties=None):
    """Return a dict of per-object arrays.

    Parameters
    ----------
    labels : (H, W) integer label image, 0 = background.
    image : optional (H, W) intensity image for per-object intensity stats.
    min_area : drop objects smaller than this many pixels.
    properties : optional explicit property list (else sensible defaults).
    """
    labels = np.asarray(labels)
    if labels.size == 0 or labels.max() == 0:
        return {}

    objects = measure.regionprops(labels, intensity_image=image)
    if not objects:
        return {}

    if properties is None:
        properties = _property_names(objects[0], with_intensity=image is not None)

    table = measure.regionprops_table(
        labels, intensity_image=image, properties=tuple(properties)
    )

    if min_area > 0 and "area" in table:
        keep = np.asarray(table["area"]) >= min_area
        table = {key: np.asarray(value)[keep] for key, value in table.items()}

    return table


def summarise(labels, image=None):
    """Object counts plus area distribution and foreground fraction."""
    labels = np.asarray(labels)
    table = measure_objects(labels, image=image)
    n_objects = int(table["label"].size) if "label" in table else 0
    areas = np.asarray(table.get("area", []), dtype=float)

    total = labels.size
    foreground = float((labels > 0).sum()) / total if total else 0.0

    return {
        "n_objects": n_objects,
        "foreground_fraction": round(foreground, 5),
        "area_mean": round(float(areas.mean()), 2) if n_objects else 0.0,
        "area_median": round(float(np.median(areas)), 2) if n_objects else 0.0,
        "area_std": round(float(areas.std()), 2) if n_objects else 0.0,
        "area_p10": round(float(np.percentile(areas, 10)), 2) if n_objects else 0.0,
        "area_p90": round(float(np.percentile(areas, 90)), 2) if n_objects else 0.0,
    }


def nearest_neighbour_stats(labels, min_area=0):
    """Centroid nearest-neighbour distances: density and clustering."""
    table = measure_objects(labels, min_area=min_area)
    n_objects = int(table["label"].size) if "label" in table else 0
    if n_objects < 2:
        return {"n_objects": n_objects, "nn_mean": 0.0, "nn_median": 0.0, "nn_min": 0.0}

    centroids = np.column_stack([table["centroid-0"], table["centroid-1"]])
    distances, _ = cKDTree(centroids).query(centroids, k=2)
    nn = distances[:, 1]
    return {
        "n_objects": n_objects,
        "nn_mean": round(float(nn.mean()), 2),
        "nn_median": round(float(np.median(nn)), 2),
        "nn_min": round(float(nn.min()), 2),
    }


def density_map(labels, bins=8):
    """2-D histogram of object centroids (a cheap spatial clustering view)."""
    table = measure_objects(labels)
    if "centroid-0" not in table:
        return np.zeros((bins, bins), dtype=np.float32)
    hist, _, _ = np.histogram2d(table["centroid-0"], table["centroid-1"], bins=bins)
    return hist.astype(np.float32)


def to_dataframe(table):
    """Optional: convert the measurement dict to a pandas DataFrame."""
    import pandas as pd

    return pd.DataFrame(table)


def save_csv(table, path):
    """Write measurements to CSV (requires pandas)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_dataframe(table).to_csv(path, index=False)


if __name__ == "__main__":
    from skimage.draw import disk

    labels = np.zeros((256, 256), dtype=np.int32)
    for index, (cy, cx, radius) in enumerate([(80, 90, 14), (170, 160, 10)], start=1):
        rr, cc = disk((cy, cx), radius, shape=labels.shape)
        labels[rr, cc] = index

    table = measure_objects(labels)
    print("columns:", sorted(table))
    print("summary:", summarise(labels))
    print("spacing:", nearest_neighbour_stats(labels))
    print("density:\n", density_map(labels, bins=4))