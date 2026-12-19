"""Audit frozen refinement under stress or on a prepared held-out dataset."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from .baseline import predict, validated_image
from .data import read_manifest, read_sample
from .metrics import localization_metrics, pooled
from .run import compare_columns, write_csv
from .stability import refine_detections


def stress_views(image, seed):
    """Produce deterministic perturbations while preserving the reference grid."""
    image = validated_image(image)
    yield "original", image
    lo, hi = np.percentile(image, [1, 99])
    image = (image - lo) / max(hi - lo, 1e-12)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(image.shape)
    stripes = rng.standard_normal((image.shape[0], 1))
    for level in (0.1, 0.25, 0.5):
        yield f"noise-{level}", image + level * noise
        yield f"stripes-{level}", image + level * stripes
    for sigma in (1.0, 2.0):
        yield f"blur-{sigma}", gaussian_filter(image, sigma)


QUALITY_FEATURES = ("agreement", "prominence", "roughness", "directionality", "spacing_mad")
TARGETS = ("f1", "gaussian_f1")


def quality_features(view, points):
    """Measure noise, directional artifacts and irregularity without labels."""
    view = validated_image(view)
    dx = np.diff(view, axis=1)
    dy = np.diff(view, axis=0)
    x_energy = np.mean(dx**2) if dx.size else 0.0
    y_energy = np.mean(dy**2) if dy.size else 0.0
    lo, hi = np.percentile(view, [1, 99])
    if len(points) >= 2:
        nearest = cKDTree(points).query(points, k=2)[0][:, 1]
        median = np.median(nearest)
        spacing_mad = np.median(np.abs(nearest - median)) / max(median, 1e-12)
    else:
        spacing_mad = 0.0
    return {
        "roughness": np.sqrt(x_energy + y_energy) / max(hi - lo, 1e-12),
        "directionality": abs(x_energy - y_energy) / max(x_energy + y_energy, 1e-12),
        "spacing_mad": spacing_mad,
    }


def quality_matrix(rows):
    matrix = np.array([[float(row[key]) for key in QUALITY_FEATURES] for row in rows])
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Expected non-empty, finite quality features.")
    return matrix


def fit_quality(inputs, targets):
    if not np.isfinite(targets).all() or np.any((targets < 0) | (targets > 1)):
        raise ValueError("Training F1 targets must be finite and in [0, 1].")
    mean = inputs.mean(axis=0)
    scale = inputs.std(axis=0)
    scale[scale < 1e-12] = 1
    design = (inputs - mean) / scale
    intercept = targets.mean(axis=0)
    weights = np.linalg.solve(
        design.T @ design + 5 * np.eye(len(QUALITY_FEATURES)),
        design.T @ (targets - intercept),
    )
    return dict(mean=mean, scale=scale, intercept=intercept, weights=weights)


def score_quality(inputs, model, *, bounded=True):
    with np.errstate(over="ignore", invalid="ignore"):
        design = (inputs - model["mean"]) / model["scale"]
        scores = model["intercept"] + design @ model["weights"]
    if not np.isfinite(scores).all():
        raise ValueError("Quality model produced a non-finite score.")
    return np.clip(scores, 0, 1) if bounded else scores


def load_quality_model(path):
    artifact = json.loads(Path(path).read_text())
    if (
        not isinstance(artifact, dict)
        or artifact.get("features") != list(QUALITY_FEATURES)
        or artifact.get("targets") != list(TARGETS)
    ):
        raise ValueError("Model uses an incompatible feature or target order.")
    parameters = artifact.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("Expected a mapping of model parameters.")
    model = {}
    for key, shape in (
        ("mean", (len(QUALITY_FEATURES),)),
        ("scale", (len(QUALITY_FEATURES),)),
        ("intercept", (len(TARGETS),)),
        ("weights", (len(QUALITY_FEATURES), len(TARGETS))),
    ):
        value = np.asarray(parameters.get(key), dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid model parameter: {key}")
        model[key] = value
    if np.any(model["scale"] <= 0):
        raise ValueError("Model feature scales must be positive.")
    return model


def image_candidates(view):
    raw = predict(view)
    smooth = predict(view, sigma=1.0)
    refined, _, agreement = refine_detections(raw, smooth)
    features = {
        "agreement": agreement, "prominence": raw["image_confidence"],
        **quality_features(view, refined),
    }
    return raw["xy"], (refined, smooth["xy"]), features


def choose_candidate(coordinates, scores):
    available = [len(points) > 0 for points in coordinates]
    if not any(available):
        return 0, 0.0
    scores = np.where(available, scores, -np.inf)
    index = int(np.argmax(scores))
    return index, float(np.clip(scores[index], 0, 1))


def infer_quality(view, model, *, detector="adaptive"):
    """Apply saved parameters to an image without reading reference coordinates."""
    if detector not in ("adaptive", "gaussian"):
        raise ValueError(f"Unknown detector policy: {detector}")
    _, coordinates, features = image_candidates(view)
    scores = score_quality(quality_matrix([features]), model, bounded=False)[0]
    if detector == "gaussian":
        score = float(np.clip(scores[1], 0, 1)) if len(coordinates[1]) else 0.0
        return coordinates[1], "gaussian", score
    index, confidence = choose_candidate(coordinates, scores)
    return coordinates[index], ("refined", "gaussian")[index], confidence


def source_digest(image):
    """Fingerprint the source pixels, excluding scene and file names."""
    data = np.ascontiguousarray(image, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(np.asarray(data.shape, dtype="<i8").tobytes())
    digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


def source_groups(rows):
    groups = {}
    for row in rows:
        fingerprint = row.get("source_sha256")
        if fingerprint:
            group = row["group_id"]
            if groups.setdefault(fingerprint, group) != group:
                raise ValueError("Identical source pixels appear under different scene groups.")
    return groups


def train_for_transfer(training, evaluation, *, bounded=True):
    train_groups = {row["group_id"] for row in training}
    if len(train_groups) < 2:
        raise ValueError("Training requires at least two source scene groups.")
    if train_groups & {row["group_id"] for row in evaluation}:
        raise ValueError("Training and evaluation contain overlapping scene groups.")
    if source_groups(training).keys() & source_groups(evaluation).keys():
        raise ValueError("Training and evaluation share identical source pixels.")
    targets = np.array([[float(row[key]) for key in TARGETS] for row in training])
    model = fit_quality(quality_matrix(training), targets)
    return score_quality(quality_matrix(evaluation), model, bounded=bounded), model


def crossfit_quality(rows, target_keys=("f1",), *, bounded=True):
    """Rank by F1 predicted without labels from any variant of the scored scene."""
    groups = np.array([row["group_id"] for row in rows])
    if len(set(groups)) < 2:
        raise ValueError("Cross-fitting needs at least two independent scene groups.")
    source_groups(rows)
    inputs = quality_matrix(rows)
    targets = np.array([[float(row[key]) for key in target_keys] for row in rows])
    scores = np.empty_like(targets)
    for group in sorted(set(groups)):
        held_out = groups == group
        model = fit_quality(inputs[~held_out], targets[~held_out])
        scores[held_out] = score_quality(inputs[held_out], model, bounded=bounded)
    return scores


def risk_table(rows):
    """Report image failure risk relative to exact expected random selection."""
    if not rows:
        raise ValueError("Cannot score zero images.")
    total_failures = sum(row["f1"] < 0.8 for row in rows)
    result = []
    rankings = ["agreement", "prominence", "random"]
    if all("crossfit_quality" in row for row in rows):
        rankings.insert(0, "crossfit_quality")
    if all("transfer_quality" in row for row in rows):
        rankings.insert(0, "transfer_quality")
    for target in (0.25, 0.5, 0.75, 0.8, 1.0):
        count = int(np.ceil(len(rows) * target))
        for ranking in rankings:
            if ranking == "random":
                failed = count * total_failures / len(rows)
            else:
                ordered = sorted(rows, key=lambda row: (-row[ranking], row["image_id"]))
                failed = sum(row["f1"] < 0.8 for row in ordered[:count])
            result.append({
                "ranking": ranking, "target_coverage": target,
                "actual_coverage": count / len(rows), "accepted": count,
                "accepted_failures": failed, "accepted_failure_rate": failed / count,
                "total_failures": total_failures,
            })
    return result


def run(dataset, out, stress=False, crossfit=False, training_rows=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, columns = [], []
    gaussian_metrics, coordinate_pairs = [], []
    adaptive = crossfit or training_rows is not None
    for index, entry in enumerate(read_manifest(dataset, "test")):
        image, truth = read_sample(dataset, entry)
        fingerprint = source_digest(image)
        views = stress_views(image, 118 + index) if stress else [("original", image)]
        for condition, view in views:
            raw, coordinates, features = image_candidates(view)
            refined, smoothed = coordinates
            if adaptive:
                gaussian_metrics.append(localization_metrics(smoothed, truth))
                coordinate_pairs.append(coordinates)
            tags = {
                "image_id": f'{entry["image_id"]}:{condition}' if stress else entry["image_id"],
                "group_id": entry["group_id"],
                "source_sha256": fingerprint,
                "condition": condition,
                "noise_level": entry["noise_level"],
            }
            rows.append({
                **tags, **features,
                **localization_metrics(refined, truth),
            })
            paired = compare_columns(raw, refined, truth, 2.0)
            columns.append({**tags, **{
                key.replace("gaussian", "refined"): value
                for key, value in paired.items()
            }})
    if adaptive:
        for row, gaussian in zip(rows, gaussian_metrics):
            row["gaussian_f1"] = gaussian["f1"]
        score_key = "crossfit_quality"
        if training_rows is None:
            scores = crossfit_quality(rows, TARGETS, bounded=False)
        else:
            score_key = "transfer_quality"
            with Path(training_rows).open(newline="") as stream:
                training = list(csv.DictReader(stream))
            scores, model = train_for_transfer(training, rows, bounded=False)
            (out / "quality_model.json").write_text(json.dumps({
                "features": QUALITY_FEATURES,
                "targets": TARGETS,
                "parameters": {key: value.tolist() for key, value in model.items()},
            }, indent=2) + "\n")
        selected, predictions = [], []
        for row, gaussian, coordinates, (refined_score, gaussian_score) in zip(
            rows, gaussian_metrics, coordinate_pairs, scores
        ):
            row[score_key] = float(np.clip(refined_score, 0, 1)) if len(coordinates[0]) else 0
            index, confidence = choose_candidate(coordinates, (refined_score, gaussian_score))
            use_gaussian = index == 1
            row["adaptive_method"] = "gaussian" if use_gaussian else "refined"
            selected.append({
                **row,
                **(gaussian if use_gaussian else {}),
                score_key: confidence,
            })
            points = coordinates[index]
            prefix = {"image_id": row["image_id"], "image_confidence": confidence}
            predictions.extend(
                [dict(prefix, x=x, y=y, confidence="") for x, y in points]
                or [dict(prefix, x="", y="", confidence="")]
            )
        write_csv(out / "adaptive_predictions.csv", predictions)
        write_csv(out / "adaptive_frames.csv", selected)
        write_csv(out / "adaptive_risk_coverage.csv", risk_table(selected))
        methods = (("refined", rows), ("gaussian", gaussian_metrics), ("adaptive", selected))
        write_csv(out / "detection_summary.csv", [
            {"method": name, **pooled(metrics)} for name, metrics in methods
        ])
        stratum_key = "condition" if stress else "noise_level"
        strata = sorted({row[stratum_key] or row["condition"] for row in rows})
        write_csv(out / "detection_by_condition.csv", [
            {"condition": stratum, "method": name, **pooled([
                result for row, result in zip(rows, metrics)
                if (row[stratum_key] or row["condition"]) == stratum
            ])}
            for stratum in strata
            for name, metrics in methods
        ])
    write_csv(out / "frames.csv", rows)
    write_csv(out / "paired_columns.csv", columns)
    write_csv(out / "risk_coverage.csv", risk_table(rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stress", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--crossfit", action="store_true")
    mode.add_argument("--training-rows", help="Labeled frames.csv from a separate development dataset")
    args = parser.parse_args()
    run(args.data, args.out, args.stress, args.crossfit, args.training_rows)
