"""Rescue weak-column detections and evaluate a locked occupancy policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .confidence_blind import NEW_BFO, views_bfo
from .data import read_manifest, read_sample
from .failure_audit import CANDIDATES
from .metrics import localization_metrics, match_coordinates, pooled
from .run import write_csv
from .smbfo_occupancy import acceptance_score
from .smbfo_transfer import BORDER
from .wei_confidence import error_at_threshold
from .wei_grouped import detector
from .wei_transfer import check_wei_metadata


def interior(points, shape):
    points = np.asarray(points).reshape(-1, 2)
    return points[((points >= BORDER) & (points < np.asarray(shape[::-1]) - BORDER)).all(axis=1)]


def close_neighbors(points, pixel_nm, distance_nm):
    if len(points) < 2:
        return np.zeros(len(points), dtype=bool)
    distances = cKDTree(points).query(points, k=2)[0][:, 1]
    return distances * pixel_nm < distance_nm


def close_fraction(points, pixel_nm, distance_nm):
    return float(close_neighbors(points, pixel_nm, distance_nm).sum() / max(len(points), 1))


def spatial_score(score, fraction, rescued, policy):
    limit = policy.get("maximum_base_close_fraction")
    return 0. if limit is not None and not rescued and fraction > limit else score


def minimum_local_occupancy(points, shape, pixel_nm, lattice_nm, grid):
    height, width = np.asarray(shape) - 2 * BORDER
    counts, _, _ = np.histogram2d(
        *points.T, bins=grid,
        range=((BORDER, width + BORDER), (BORDER, height + BORDER)),
    )
    expected_per_cell = 2 * (width * height) * (pixel_nm / lattice_nm / grid) ** 2
    return float(counts.min() / expected_per_cell)


def evaluate_crop(image, pixel_nm, policy):
    if not np.isfinite(pixel_nm) or pixel_nm <= 0 or min(image.shape) <= 2 * BORDER:
        raise ValueError("A calibrated image with a nonempty interior is required.")
    area_nm2 = np.prod(np.asarray(image.shape) - 2 * BORDER) * pixel_nm**2
    expected = 2 * area_nm2 / policy["lattice_nm"]**2

    def detect(settings):
        return interior(detector(image, pixel_nm, settings), image.shape)

    base = detect(policy["base_detector"])
    base_occupancy = len(base) / expected
    base_score = acceptance_score(base_occupancy, policy["maximum_occupancy"])
    rescued = base_occupancy < policy["minimum_occupancy"]
    points = detect(policy["rescue_detector"]) if rescued else base
    fraction = len(points) / expected
    clustered = close_fraction(points, pixel_nm, policy["minimum_spacing_nm"])
    score = acceptance_score(fraction, policy["maximum_occupancy"])
    if rescued and clustered > policy["maximum_close_fraction"]:
        score = 0.
    return base, points, base_score, score, base_occupancy, fraction, clustered, rescued


def wei_views(directory, material):
    source = check_wei_metadata(directory)["records"]
    for row in read_manifest(directory, "test"):
        if source[row["image_id"]]["material"] == material:
            image, truth = read_sample(directory, row)
            yield row["image_id"], row["group_id"], image, truth, float(row["pixel_size_nm"])


def run(views, policy, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, diagnostics = [], []
    methods = ["v4", "v5"]
    if "maximum_base_close_fraction" in policy:
        methods.append("v6")
    floor = policy.get("minimum_base_local_occupancy")
    if floor is not None:
        methods.append("v7")
    for identity, group, image, truth, pixel_nm in views:
        nonfinite = int(np.count_nonzero(~np.isfinite(image)))
        if nonfinite:
            base = selected = np.empty((0, 2))
            base_score = score = base_occupancy = fraction = clustered = 0.
            rescued = False
        else:
            base, selected, base_score, score, base_occupancy, fraction, clustered, rescued = (
                evaluate_crop(image, pixel_nm, policy)
            )
        reference = interior(truth, image.shape)
        original = localization_metrics(base, reference, pixel_size_nm=pixel_nm)
        revised = localization_metrics(selected, reference, pixel_size_nm=pixel_nm) if rescued else original
        versions = [("v4", base_score, base_occupancy, original), ("v5", score, fraction, revised)]
        local_min = None
        if "v6" in methods:
            spatial = spatial_score(score, clustered, rescued, policy)
            versions.append(("v6", spatial, fraction, revised))
            if floor is not None:
                local_min = minimum_local_occupancy(
                    base, image.shape, pixel_nm, policy["lattice_nm"], policy["local_grid"]
                )
                local_score = 0. if not rescued and local_min < floor else spatial
                versions.append(("v7", local_score, fraction, revised))
            if score >= policy["minimum_occupancy"] and revised["f1"] < .8:
                close = close_neighbors(selected, pixel_nm, policy["minimum_spacing_nm"])
                pairs, _ = match_coordinates(selected, reference)
                diagnostics.append({
                    "image_id": identity, "group_id": group, "close_predictions": int(close.sum()),
                    "close_predictions_unmatched": int(close.sum() - close[pairs[:, 0]].sum()),
                    "reference_close_fraction": close_fraction(reference, pixel_nm, policy["minimum_spacing_nm"]),
                })
        for method, value, ratio, metrics in versions:
            records.append({
                "image_id": identity, "group_id": group, "method": method,
                "score": value, "rescued": rescued and method != "v4",
                "occupancy": ratio, "nonfinite_pixels": nonfinite,
                "minimum_base_local_occupancy": local_min,
                "close_fraction": clustered if method != "v4" else None,
                **metrics, "base_f1": original["f1"],
            })
    summaries = []
    cutoff = policy["minimum_occupancy"]
    for name in methods:
        chosen = [r for r in records if r["method"] == name]
        summaries.append({
            "method": name, **error_at_threshold(chosen, cutoff),
            "successful_rejected": sum(r["f1"] >= .8 and r["score"] < cutoff for r in chosen),
            "failed_rejected": sum(r["f1"] < .8 and r["score"] < cutoff for r in chosen),
            "accepted_on_original_failures": sum(r["base_f1"] < .8 and r["score"] >= cutoff for r in chosen),
            "invalid_images": sum(row["nonfinite_pixels"] > 0 for row in chosen),
            "pooled_f1": pooled(chosen)["f1"],
        })
    write_csv(output / "frames.csv", records)
    write_csv(output / "threshold.csv", summaries)
    if diagnostics:
        write_csv(output / "spatial-diagnostics.csv", diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--source", choices=("smbfo-v3", "smbfo-v4", "smbfo-v6", "smbfo-v6-extension", "smbfo-v7", "wei"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--policy", default="results/confidence-v5-rescue.json")
    args = parser.parse_args()
    policy = json.loads(Path(args.policy).read_text())
    if list(CANDIDATES["previous"]) != policy["base_detector"]:
        raise ValueError("Frozen base settings differ from the detector configuration.")
    sources = {"smbfo-v3": NEW_BFO,
               "smbfo-v4": json.loads(Path("results/confidence-v4-smbfo.json").read_text())["external_fields"]}
    if args.source in ("smbfo-v6", "smbfo-v7"):
        if "external_fields" not in policy:
            parser.error("this source requires a policy with pinned external fields")
        sources[args.source] = policy["external_fields"]
    if args.source == "wei":
        views = wei_views(args.source_dir, policy["external_material"])
    elif args.source == "smbfo-v6-extension":
        extension = json.loads(Path("results/confidence-v6-extension-protocol.json").read_text())
        views = views_bfo(args.source_dir, extension["fields"], extension["grid"])
    else:
        grid = policy.get("external_grid") if args.source == "smbfo-v7" else None
        views = (views_bfo(args.source_dir, sources[args.source], grid) if grid is not None
                 else views_bfo(args.source_dir, sources[args.source]))
    run(views, policy, args.out)


if __name__ == "__main__":
    main()
