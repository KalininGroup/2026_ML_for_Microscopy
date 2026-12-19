"""Measure detector settings on Wei with entire material families held out."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .baseline import predict, validated_image
from .data import read_manifest, read_sample
from .metrics import localization_metrics, pooled
from .run import write_csv
from .wei_transfer import check_wei_metadata, exploratory_detectors

# Gaussian widths and minimum peak distances are in nanometers.
SETTINGS = {
    "scale_baseline": (0.016, 0.064, 0.25, False),
    "background_baseline": (0.016, 0.064, 0.25, True),
    "broader": (0.035, 0.110, 0.22, False),
    "broader_local": (0.035, 0.110, 0.22, True),
    "stronger_local": (0.035, 0.110, 0.33, True),
    "wide_local": (0.050, 0.145, 0.25, True),
    "wide_strict": (0.050, 0.145, 0.38, True),
    "dense_local": (0.028, 0.085, 0.18, True),
    "large_spacing": (0.025, 0.160, 0.26, True),
}


def family(material):
    return re.sub(r"_\d+L$", "", material.partition("[")[0].strip())


def detector(image, pixel_nm, settings, *, euclidean_candidates=False):
    if not np.isfinite(pixel_nm) or pixel_nm <= 0:
        raise ValueError("Detector settings in nanometers require a positive pixel calibration.")
    sigma_nm, distance_nm, threshold, local = settings
    sigma = float(np.clip(sigma_nm / pixel_nm, 0.5, 6.0))
    separation = int(np.clip(round(distance_nm / pixel_nm), 2, 32))
    if local:
        image = image - gaussian_filter(image, sigma=max(5.0, 2.0 * separation))
    radius = max(1, int(separation / np.sqrt(2))) if euclidean_candidates else None
    return predict(image, sigma, separation, threshold, candidate_radius=radius)["xy"]


def choose_setting(development, methods):
    """Give each reference group equal weight when selecting a setting."""
    scores = defaultdict(list)
    for row in development:
        scores[row["method"], row["group_id"]].append(row["f1"])
    if not scores:
        raise ValueError("No development groups for the held-out family.")
    means = {
        method: np.mean([np.mean(values) for (name, _), values in scores.items() if name == method])
        for method in methods
    }
    return max(methods, key=means.__getitem__)


def cross_validate(rows, methods):
    groups_by_family = defaultdict(set)
    for row in rows:
        groups_by_family[row["family"]].add(row["group_id"])
    selected = []
    for held_out, groups in sorted(groups_by_family.items()):
        development = [row for row in rows if row["group_id"] not in groups]
        method = choose_setting(development, methods)
        selected.extend(
            {**row, "method": "held_out_selection", "selected_setting": method}
            for row in rows if row["family"] == held_out and row["method"] == method
        )
    return selected


def export_selected(dataset, entries, selected, out):
    settings_by_image = {row["image_id"]: row["selected_setting"] for row in selected}
    predictions = []
    for entry in entries:
        image, _ = read_sample(dataset, entry)
        settings = SETTINGS[settings_by_image[entry["image_id"]]]
        xy = detector(validated_image(image), float(entry["pixel_size_nm"]), settings)
        # A constant score satisfies the localization scorer's CSV contract.
        # This detector has no fitted image-level confidence model.
        prefix = {"image_id": entry["image_id"], "image_confidence": 0.0}
        predictions.extend(
            [dict(prefix, x=x, y=y, confidence="") for x, y in xy]
            or [dict(prefix, x="", y="", confidence="")]
        )
    write_csv(out, predictions)


def run(dataset, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = check_wei_metadata(dataset)["records"]
    rows = []
    entries = read_manifest(dataset, "test")
    for entry in entries:
        image, truth = read_sample(dataset, entry)
        image = validated_image(image)
        pixel_nm = float(entry["pixel_size_nm"])
        material = records[entry["image_id"]]["material"]
        previous = exploratory_detectors(image, pixel_nm)
        for method, settings in SETTINGS.items():
            if method == "scale_baseline":
                xy = previous["scale_gaussian"][0]
            elif method == "background_baseline":
                xy = previous["local_background"][0]
            else:
                xy = detector(image, pixel_nm, settings)
            rows.append({
                "image_id": entry["image_id"], "group_id": entry["group_id"],
                "family": family(material), "method": method,
                **localization_metrics(xy, truth, pixel_size_nm=pixel_nm),
                "f1_at_50pm": localization_metrics(xy, truth, tolerance=.05 / pixel_nm)["f1"],
            })
    selected = cross_validate(rows, tuple(SETTINGS))
    write_csv(out / "selected.csv", selected)
    export_selected(dataset, entries, selected, out / "predictions.csv")
    write_csv(out / "comparison.csv", [
        {"method": method, **pooled(matches),
         "failed_views": sum(row["f1"] < .8 for row in matches),
         "mean_view_f1_at_50pm": np.mean([row["f1_at_50pm"] for row in matches])}
        for method, matches in [
            *((method, [row for row in rows if row["method"] == method]) for method in SETTINGS),
            ("held_out_selection", selected),
        ]
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.data, args.out)
