"""Measure frozen external transfer on experimental Wei /raw images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .audit import choose_candidate, image_candidates, load_quality_model, quality_matrix, score_quality
from .baseline import predict, validated_image
from .data import read_manifest, read_sample
from .metrics import localization_metrics, pooled
from .operating_point import needs_review, operating_counts
from .run import write_csv


def check_wei_metadata(dataset):
    metadata = json.loads((Path(dataset) / "metadata.json").read_text())
    if metadata.get("source") != "https://doi.org/10.18126/E73H-3W6N" or metadata.get("image_key") != "/raw":
        raise ValueError("Expected the experimental-only Wei /raw import.")
    return metadata


def predict_frozen(image, model):
    raw, candidates, features = image_candidates(image)
    scores = score_quality(quality_matrix([features]), model, bounded=False)[0]
    index, score = choose_candidate(candidates, scores)
    gaussian_score = float(np.clip(scores[1], 0, 1)) if len(candidates[1]) else 0.0
    return {
        "raw": (raw, None),
        "raw_refined": (candidates[0], None),
        "gaussian_ranked": (candidates[1], gaussian_score),
        "adaptive": (candidates[index], score),
    }


def calibration_band(pixel_nm):
    if pixel_nm is None:
        return "missing"
    if pixel_nm <= 0.012:
        return "at most 12 pm/px"
    if pixel_nm <= 0.020:
        return "12–20 pm/px"
    return "above 20 pm/px"


def exploratory_detectors(image, pixel_nm):
    """Fixed physical-scale and additive background controls, without fitting Wei labels."""
    image = validated_image(image)
    if pixel_nm is None:
        sigma, separation = 1.0, 4
    elif not np.isfinite(pixel_nm) or pixel_nm <= 0:
        raise ValueError("Pixel calibration must be positive and finite.")
    else:
        sigma = float(np.clip(0.016 / pixel_nm, 0.5, 2.0))
        separation = int(np.clip(round(0.064 / pixel_nm), 2, 12))
    background = gaussian_filter(image, sigma=max(5.0, 2.0 * separation))
    corrected = image - background
    return {
        "scale_gaussian": (predict(image, sigma=sigma, min_distance=separation)["xy"], None),
        "local_background": (predict(corrected, sigma=sigma, min_distance=separation)["xy"], None),
    }


def measure_predictions(rows, dataset, model, records, prediction_method):
    frames, predictions = [], []
    for row in rows:
        image, truth = read_sample(dataset, row)
        pixel_nm = float(row["pixel_size_nm"]) if row["pixel_size_nm"] else None
        material = records.get(row["image_id"], {}).get("material", "unreported")
        for method, (coords, score) in prediction_method(image, model, pixel_nm).items():
            frame = {
                "image_id": row["image_id"], "group_id": row["group_id"], "method": method,
                "material": material, "pixel_size_nm": pixel_nm, "calibration_band": calibration_band(pixel_nm),
                "score": score,
                **localization_metrics(coords, truth, pixel_size_nm=pixel_nm),
            }
            if pixel_nm:
                # A descriptive sensitivity check. Pass/fail remains the official 2 px criterion.
                frame["f1_at_50pm"] = localization_metrics(coords, truth, tolerance=0.05 / pixel_nm)["f1"]
            else:
                frame["f1_at_50pm"] = None
            frames.append(frame)
            if score is not None:
                prefix = {"image_id": row["image_id"], "method": method, "image_confidence": score}
                predictions.extend(
                    [dict(prefix, x=x, y=y, confidence="") for x, y in coords]
                    or [dict(prefix, x="", y="", confidence="")]
                )
    return frames, predictions


def summarize_frames(frames):
    summaries = []
    for method in dict.fromkeys(row["method"] for row in frames):
        scores = [row for row in frames if row["method"] == method]
        strata = [("all", "all", scores)]
        for field in ("material", "calibration_band"):
            for name in sorted({row[field] for row in scores}):
                strata.append((field, name, [row for row in scores if row[field] == name]))
        for field, name, rows in strata:
            calibrated = [row for row in rows if row["f1_at_50pm"] is not None]
            errors = [row for row in calibrated if row["mean_error_nm"] is not None]
            summaries.append({
                "method": method, "stratum": field, "value": name,
                "label_groups": len({row["group_id"] for row in rows}),
                "fails_f1_below_0_8": sum(row["f1"] < 0.8 for row in rows),
                **pooled(rows),
                "n_calibrated": len(calibrated),
                "mean_view_f1_at_50pm": np.mean([row["f1_at_50pm"] for row in calibrated]) if calibrated else None,
                "mean_view_error_nm": np.mean([row["mean_error_nm"] for row in errors]) if errors else None,
            })
    return summaries


def run(dataset, model_file, policy_file, out, *, exploratory=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = check_wei_metadata(dataset)
    model = load_quality_model(model_file)
    policy = json.loads(Path(policy_file).read_text())
    model_sha = hashlib.sha256(Path(model_file).read_bytes()).hexdigest()
    if model_sha != policy.get("model_sha256") or policy.get("detector") != "gaussian":
        raise ValueError("The frozen detector model does not match the threshold policy.")
    rows = read_manifest(dataset, "test")
    if any(row["domain"] != "experimental" for row in rows):
        raise ValueError("Wei transfer benchmark requires experimental images only.")
    def methods(image, model, pixel_nm):
        baseline = predict_frozen(image, model)
        if exploratory:
            baseline.update(exploratory_detectors(image, pixel_nm))
        return baseline

    frames, predictions = measure_predictions(rows, dataset, model, metadata.get("records", {}), methods)
    write_csv(out / "frames.csv", frames)
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "detection.csv", summarize_frames(frames))
    selected = [row for row in frames if row["method"] == "gaussian_ranked"]
    counterfactual = {
        key.replace("scene", "label_group"): value
        for key, value in operating_counts(selected, policy["threshold"]).items()
    }
    write_csv(out / "threshold.csv", [{
        **counterfactual,
        "operationally_accepted": sum(
            not needs_review(row["score"], policy, model_sha256=model_sha) for row in selected
        ),
    }])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()
    run(args.data, args.model, args.policy, args.out, exploratory=args.exploratory)
