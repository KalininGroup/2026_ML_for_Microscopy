"""Apply frozen thresholds to saved candidates; all label access occurs after inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--expanded", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
role = "expanded" if args.expanded else "development"
out = root / "results" / f"precision_{role}"
calibration_bytes = (root / "precision_calibration.json").read_bytes()
calibration = json.loads(calibration_bytes)
config_hash = hashlib.sha256((root / "precision_config.json").read_bytes()).hexdigest()
assert calibration["config_sha256"] == config_hash
with (out / "inference.csv").open() as handle:
    inference = list(csv.DictReader(handle))
rows = []
for record in inference:
    image_id, method, count = record["image_id"], record["method"], int(record["pixels_per_8x8"])
    assert record["config_sha256"] == config_hash
    if args.expanded:
        assert record["frozen_calibration_sha256"] == hashlib.sha256(calibration_bytes).hexdigest()
    saved = np.load(out / f"candidates_image{image_id}_{method}_k{count}.npz")
    boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
    truth = boxes[:, [2, 1]] * 1024 - .5
    if method == "legacy_direct":
        policies = [("legacy_fixed3", 3.)]
    else:
        choice = [c for c in calibration["choices"] if c["method"] == method and c["pixels_per_8x8"] == count][0]
        policies = [("common_threshold3", 3.), ("development_calibrated", choice["threshold"])]
    for policy, threshold in policies:
        points = saved["coordinates_yx"][saved["scores"] >= threshold]
        errors = np.array([])
        matched_pi = np.array([], dtype=int)
        matched_ti = np.array([], dtype=int)
        if len(points):
            distances = np.linalg.norm(points[:, None]-truth[None, :], axis=2)
            pi, ti = linear_sum_assignment(np.where(distances <= 5, distances, 1e9))
            good = distances[pi, ti] <= 5
            errors = distances[pi, ti][good]
            matched_pi, matched_ti = pi[good], ti[good]
        tp = len(errors)
        row = dict(record)
        row.update(policy=policy, threshold=threshold, tp=tp, fp=len(points)-tp, fn=len(truth)-tp,
            precision=tp/len(points) if len(points) else None, recall=tp/len(truth),
            matched_error_sum_px=float(errors.sum()), localization_error_px=float(errors.mean()) if tp else None,
            calibration_sha256=hashlib.sha256(calibration_bytes).hexdigest())
        rows.append(row)
        np.savez_compressed(out / f"scored_image{image_id}_{method}_{policy}_k{count}.npz",
            coordinates_yx=points, matched_prediction_indices=matched_pi,
            matched_truth_indices=matched_ti, errors_px=errors)
with (out / "metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"Saved {len(rows)} scored rows: {role}")
