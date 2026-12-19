"""Diagnose Wei failures and test image-driven detector selection on real frames."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from .audit import source_digest
from .baseline import validated_image
from .data import read_manifest, read_sample
from .metrics import localization_metrics, match_coordinates, pooled
from .run import write_csv
from .restricted_pickle import load_names
from .stability import refine_raw
from .wei_grouped import SETTINGS, detector, family
from .wei_transfer import check_wei_metadata

CANDIDATES = {
    "previous": SETTINGS["dense_local"],
    "weak_peaks": (.028, .085, .08, True),
    "close_weak_peaks": (.023, .063, .10, True),
    "strong_smoothing": (.042, .085, .16, True),
    "strict_peaks": (.029, .095, .30, True),
    "global_background": (.028, .085, .18, False),
}


def image_measurements(image, pixel_nm):
    image = validated_image(image)
    # Native pixel fallback corresponds to sigma 1.4 px and distance 4 px in
    # the previous setting. The value is not a measured physical calibration.
    scale = pixel_nm or .020
    points = [detector(image, scale, settings) for settings in CANDIDATES.values()]
    lo, hi = np.percentile(image, [1, 99])
    normalized = (image - lo) / max(hi - lo, 1e-12)
    dx, dy = np.diff(normalized, axis=1), np.diff(normalized, axis=0)
    x_energy = np.mean(dx * dx) if dx.size else 0
    y_energy = np.mean(dy * dy) if dy.size else 0
    base = points[0]
    features = [
        np.log(scale / .020),
        np.log1p(np.sqrt(x_energy + y_energy)),
        abs(x_energy - y_energy) / max(x_energy + y_energy, 1e-12),
        np.log1p(len(base) * scale**-2 / image.size),
        np.log((len(points[1]) + 1) / (len(base) + 1)),
        np.log((len(points[3]) + 1) / (len(base) + 1)),
    ]
    return points, np.asarray(features)


def learn(rows, *, raw_refined=False):
    if not rows:
        raise ValueError("Detector selection requires reference groups in development.")
    x = np.asarray([row["features"] for row in rows])
    y = np.asarray([
        [row["raw_refined"]["f1"]] if raw_refined else [s["f1"] for s in row["metrics"]]
        for row in rows
    ])
    groups = defaultdict(int)
    for row in rows:
        groups[row["group_id"]] += 1
    weights = np.array([1 / groups[row["group_id"]] for row in rows])
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - center)**2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1
    intercept = np.average(y, axis=0, weights=weights)
    z = (x - center) / scale
    ridge = np.linalg.solve(z.T @ (weights[:, None] * z) + 10 * np.eye(z.shape[1]),
                            z.T @ (weights[:, None] * (y - intercept)))
    return center, scale, intercept, ridge


def choose(features, model, margin=.025):
    center, scale, intercept, ridge = model
    scores = intercept + (features - center) / scale @ ridge
    # Keep the existing detector when a different preset offers only a small
    # predicted gain on a cohort with limited development data.
    adjusted = scores.copy()
    adjusted[1:] -= margin
    swapped = int(np.argmax(adjusted))
    return swapped, float(np.clip(scores[swapped], 0, 1))


def source_metadata(path, checksum):
    import h5py

    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError("Wei metadata source differs from the prepared dataset.")
    records = {}
    with h5py.File(path) as source:
        table = source["metadata/table"]
        keys = load_names(table.attrs["values_block_1_kind"])
        fields = load_names(table.attrs["values_block_0_kind"])
        for row in table:
            identity = row["values_block_1"][keys.index("key")].decode()
            values = dict(zip(fields, row["values_block_0"], strict=True))
            records[f"wei-{identity}"] = {
                f"source_{key}": float(values[key]) if np.isfinite(values[key]) else ""
                for key in ("contrast", "resolution_pm")
            }
    return records


def evaluate_images(dataset, materials, metadata=None):
    rows = []
    for entry in read_manifest(dataset, "test"):
        image, truth = read_sample(dataset, entry)
        pixel_nm = float(entry["pixel_size_nm"]) if entry["pixel_size_nm"] else None
        points, features = image_measurements(image, pixel_nm)
        metrics = [localization_metrics(xy, truth) for xy in points]
        row = dict(entry, family=family(materials.get(entry["image_id"], "unknown")),
                   features=features, metrics=metrics,
                   source_sha256=source_digest(image),
                   raw_refined=localization_metrics(refine_raw(image)[0], truth))
        if metrics[0]["f1"] < .8:
            base = points[0]
            pairs, _ = match_coordinates(base, truth)
            unmatched = np.ones(len(truth), dtype=bool)
            unmatched[pairs[:, 1]] = False
            nearest = cKDTree(base).query(truth[unmatched])[0] if len(base) else np.full(unmatched.sum(), np.inf)
            misses_near = int(np.count_nonzero(nearest <= 4))
            row["diagnosis"] = {
                "pixel_size_pm": pixel_nm * 1000 if pixel_nm is not None else "",
                "base_false_positives": metrics[0]["fp"],
                "base_missed_columns": metrics[0]["fn"],
                "missed_within_4px_of_prediction": misses_near,
                "missed_without_prediction_within_4px": int(unmatched.sum()) - misses_near,
                "f1_at_4px": localization_metrics(base, truth, tolerance=4)["f1"],
                **(metadata or {}).get(entry["image_id"], {}),
            }
        rows.append(row)
    return rows


def held_out_predictions(rows, margin=.025):
    groups = defaultdict(set)
    for row in rows:
        groups[row["family"]].add(row["group_id"])
    models = {
        label: learn([row for row in rows if row["group_id"] not in ids])
        for label, ids in groups.items()
    }
    return [choose(row["features"], models[row["family"]], margin) for row in rows]


def guarded_predictions(rows):
    results = {}
    margins = (.025, .06, .10, .15, float("inf"))
    for label in sorted({row["family"] for row in rows}):
        test = [row for row in rows if row["family"] == label]
        test_groups = {row["group_id"] for row in test}
        development = [row for row in rows if row["group_id"] not in test_groups]
        # Select the minimum predicted gain inside development folds only.
        candidates = []
        for margin in margins:
            choices = held_out_predictions(development, margin)
            score = pooled([
                row["metrics"][index] for row, (index, _) in zip(development, choices, strict=True)
            ])["f1"]
            candidates.append((score, margin))
        _, margin = max(candidates)
        model = learn(development)
        for row in test:
            results[row["image_id"]] = (*choose(row["features"], model, margin), margin)
    return [results[row["image_id"]] for row in rows]


def low_contrast_trial(rows, dataset, metadata):
    """Test extra smoothing only on the diagnosed low-contrast acquisition band."""
    manifest = {row["image_id"]: row for row in read_manifest(dataset, "test")}
    results = []
    for row in rows:
        image_id = row["image_id"]
        contrast = metadata.get(image_id, {}).get("source_contrast", "")
        previous = row["metrics"][0]
        result = previous
        corrected = contrast != "" and contrast <= .08
        if corrected:
            entry = manifest[image_id]
            image, truth = read_sample(dataset, entry)
            settings = CANDIDATES["strong_smoothing"]
            points = detector(validated_image(image), float(entry["pixel_size_nm"]), settings)
            result = localization_metrics(points, truth)
        results.append({
            "image_id": image_id, "contrast": contrast, "extra_smoothing": corrected,
            "previous_f1": previous["f1"], **result,
        })
    return results


def report(rows, choices, out):
    cases = []
    for row, (index, confidence, *margin) in zip(rows, choices, strict=True):
        previous, current = row["metrics"][0], row["metrics"][index]
        cases.append({
            "image_id": row["image_id"], "group_id": row["group_id"], "family": row["family"],
            "setting": tuple(CANDIDATES)[index], "score": confidence,
            "minimum_gain": (margin[0] if np.isfinite(margin[0]) else "retain_previous") if margin else "",
            "previous_f1": previous["f1"], **current,
        })
    write_csv(out / "frames.csv", cases)
    write_csv(out / "summary.csv", [
        {"method": method, **pooled(metrics), "failed_views": sum(x["f1"] < .8 for x in metrics)}
        for method, metrics in (("previous", [r["metrics"][0] for r in rows]), ("selected", cases))
    ])
    if any("diagnosis" in row for row in rows):
        write_csv(out / "failures.csv", [
            {**case, **row["diagnosis"], **{
                f"{method}_f1": metric["f1"]
                for method, metric in zip(CANDIDATES, row["metrics"], strict=True)
            }}
            for row, case in zip(rows, cases, strict=True) if "diagnosis" in row
        ])
    order = sorted(cases, key=lambda row: (-row["score"], row["image_id"]))
    write_csv(out / "ranking.csv", [
        {"requested_coverage": coverage, "accepted": n,
         "failed_accepted": sum(row["f1"] < .8 for row in order[:n]),
         "expected_random_failures": n * sum(row["f1"] < .8 for row in cases) / len(cases)}
        for coverage in (.5, .8, 1.) for n in [int(np.ceil(len(cases) * coverage))]
    ])


def run(wei, external, out, *, wei_source=None):
    out = Path(out)
    info = check_wei_metadata(wei)
    metadata = source_metadata(wei_source, info["source_sha256"]) if wei_source else None
    development = evaluate_images(
        wei, {key: value["material"] for key, value in info["records"].items()}, metadata
    )
    for name in ("wei", "external"):
        (out / name).mkdir(parents=True, exist_ok=True)
    report(development, held_out_predictions(development), out / "wei")
    model = learn(development)
    other = evaluate_images(external, {})
    if {r["source_sha256"] for r in other} & {r["source_sha256"] for r in development}:
        raise ValueError("The external cohort contains an exact copy of a development image.")
    report(other, [choose(row["features"], model) for row in other], out / "external")
    guarded = out / "wei-guarded"
    guarded.mkdir(exist_ok=True)
    report(development, guarded_predictions(development), guarded)
    if metadata is not None:
        write_csv(out / "wei" / "low_contrast_trial.csv", low_contrast_trial(development, wei, metadata))
    # Earlier raw-seeded refinement is the established no-calibration mode.
    # Only its rank is fitted here, using Wei labels exclusively.
    center, scale, intercept, ridge = learn(development, raw_refined=True)
    external_scores = np.clip(intercept + (np.array([r["features"] for r in other]) - center) / scale @ ridge, 0, 1)
    fallback = [
        {"image_id": row["image_id"], "score": float(score[0]), **row["raw_refined"]}
        for row, score in zip(other, external_scores, strict=True)
    ]
    write_csv(out / "external" / "raw_refined.csv", fallback)
    rank = spearmanr([row["score"] for row in fallback], [row["f1"] for row in fallback]).statistic
    write_csv(out / "external" / "raw_refined_summary.csv", [{
        **pooled(fallback),
        "failed_views": sum(r["f1"] < .8 for r in fallback),
        "score_f1_spearman": float(rank) if np.isfinite(rank) else None,
        "score_f1_mae": float(np.mean([abs(r["score"] - r["f1"]) for r in fallback])),
    }])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wei", required=True)
    parser.add_argument("--external", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--wei-source", help="Verified original Wei HDF5 for acquisition metadata")
    args = parser.parse_args()
    run(args.wei, args.external, args.out, wei_source=args.wei_source)
