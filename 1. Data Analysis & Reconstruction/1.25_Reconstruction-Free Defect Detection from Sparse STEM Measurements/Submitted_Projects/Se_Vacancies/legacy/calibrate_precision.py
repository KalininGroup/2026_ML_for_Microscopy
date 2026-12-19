"""Choose thresholds using only development frames 1-3, never expanded-frame labels."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parent
config_bytes = (root / "precision_config.json").read_bytes()
config = json.loads(config_bytes)
out = root / "results" / "precision_development"
with (out / "inference.csv").open() as handle:
    inference = list(csv.DictReader(handle))
assert set(r["image_id"] for r in inference) == {"1", "2", "3"}
search = []
choices = []
for count in config["pixels_per_block"]:
    for method in ["lattice_site_direct", "nearest_lattice_sites", "harmonic_lattice_sites"]:
        options = []
        for threshold in config["calibration_thresholds"]:
            tp = fp = fn = 0
            for image_id in config["development_frames"]:
                saved = np.load(out / f"candidates_image{image_id}_{method}_k{count}.npz")
                points = saved["coordinates_yx"][saved["scores"] >= threshold]
                boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
                truth = boxes[:, [2, 1]] * 1024 - .5
                matched = 0
                if len(points):
                    distances = np.linalg.norm(points[:, None]-truth[None, :], axis=2)
                    pi, ti = linear_sum_assignment(np.where(distances <= 5, distances, 1e9))
                    matched = int(np.sum(distances[pi, ti] <= 5))
                tp += matched
                fp += len(points)-matched
                fn += len(truth)-matched
            precision = tp/(tp+fp) if tp+fp else 0
            recall = tp/(tp+fn)
            f05 = 1.25*tp/(1.25*tp+.25*fn+fp) if tp+fp else 0
            option = dict(pixels_per_8x8=count, method=method, threshold=threshold, tp=tp, fp=fp, fn=fn,
                precision=precision, recall=recall, f05=f05,
                recall_constraint_met=recall >= config["calibration_minimum_recall"])
            options.append(option)
            search.append(option)
        feasible = [o for o in options if o["recall_constraint_met"]]
        if not feasible:
            feasible = options
        ranking = np.argsort([-o["f05"] for o in feasible], kind="stable")
        choices.append(feasible[int(ranking[0])])
calibration = dict(status="FROZEN_DEVELOPMENT_ONLY", development_frames=config["development_frames"],
    config_sha256=hashlib.sha256(config_bytes).hexdigest(), objective=config["calibration_objective"],
    expanded_labels_used=False, choices=choices)
(root / "precision_calibration.json").write_text(json.dumps(calibration, indent=2))
with (out / "calibration_search.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=search[0].keys())
    writer.writeheader()
    writer.writerows(search)
for row in choices:
    print(f"k={row['pixels_per_8x8']} {row['method']} threshold={row['threshold']} dev P={row['precision']:.3f} R={row['recall']:.3f} F0.5={row['f05']:.3f} constraint={row['recall_constraint_met']}")
