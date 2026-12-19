"""Check pairwise nearest-neighbor spacings on the same matched reference columns."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .data import read_manifest, read_sample, validate_xy
from .metrics import match_coordinates
from .run import write_csv


def spacing_errors(first, second, truth, tolerance=2.0):
    """Measure pixel spacing errors using shared matches on the full reference graph."""
    matched = []
    for xy in (first, second):
        pairs, _ = match_coordinates(xy, truth, tolerance)
        matched.append({ref: xy[pred] for pred, ref in pairs})
    common = matched[0].keys() & matched[1].keys()
    if len(truth) < 2:
        return np.empty((0, 2)), 0
    distances = cdist(truth, truth)
    np.fill_diagonal(distances, np.inf)
    edges = {
        tuple(sorted((i, j)))
        for i, j in enumerate(distances.argmin(axis=1))
    }
    error = []
    for left, right in sorted(edges):
        if left in common and right in common:
            reference_length = distances[left, right]
            error.append([
                abs(np.linalg.norm(coords[left] - coords[right]) - reference_length)
                for coords in matched
            ])
    return np.asarray(error, dtype=float).reshape(-1, 2), len(edges)


def audit(dataset, prediction_files, out, left_method="raw", right_method="raw_refined"):
    points = {}
    for path in prediction_files:
        file_rows = {}
        with Path(path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["method"] in (left_method, right_method):
                    matches = file_rows.setdefault((row["image_id"], row["method"]), [])
                    if bool(row["x"]) != bool(row["y"]):
                        raise ValueError(f"Incomplete prediction for {row['image_id']}.")
                    matches.append([float(row["x"]), float(row["y"])] if row["x"] else None)
        if points.keys() & file_rows.keys():
            raise ValueError("An image and method appear in multiple prediction files.")
        for key, values in file_rows.items():
            if None in values:
                if values != [None]:
                    raise ValueError(f"Invalid empty detection row: {key}")
                values = []
            points[key] = values
    rows = []
    for row in read_manifest(dataset, "test"):
        image_id = row["image_id"]
        image, reference = read_sample(dataset, row)
        keys = [(image_id, method) for method in (left_method, right_method)]
        if any(key not in points for key in keys):
            raise ValueError(f"Missing raw or refined detections for {image_id}.")
        first, second = [validate_xy(points[key], image.shape) for key in keys]
        errors, total = spacing_errors(first, second, reference)
        rows.append({
            "image_id": image_id, "total_reference_edges": total,
            "shared_measured_edges": len(errors),
            "left_method": left_method, "right_method": right_method,
            "left_mean_spacing_error_px": float(errors[:, 0].mean()) if len(errors) else "",
            "right_mean_spacing_error_px": float(errors[:, 1].mean()) if len(errors) else "",
        })
    write_csv(out, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    audit(args.data, args.predictions, args.out)
