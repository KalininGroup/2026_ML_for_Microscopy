"""Whole-frame WSe2 diagnostic, provisional masks; no official split or challenge score."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import center_of_mass, find_objects, gaussian_filter, label, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sweep", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
out = root / "results" / ("real_diagnostic_sweep" if args.sweep else "real_diagnostic_smoke")
out.mkdir(parents=True, exist_ok=True)
mask_root = root / "masks" / "provisional_block8_seed125"
manifest = json.loads((mask_root / "manifest.json").read_text())
counts = [6]
image_ids = ["1"]
if args.sweep:
    counts = [1, 3, 6, 13]
    image_ids = ["1", "2", "3"]  # source filenames only, not acquisition IDs
threshold = 0.22  # frozen synthetic setting; uint8 intensity divided by 255 only
tolerance = 5.0
nms_radius = 8
rows = []
audits = []
dy, dx = np.mgrid[-nms_radius:nms_radius+1, -nms_radius:nms_radius+1]
disk = (dy*dy + dx*dx <= nms_radius*nms_radius)
for image_id in image_ids:
    prefix = root / "data" / "atomic_defects__WSe2__"
    image_path = Path(str(prefix) + f"image__{image_id}.png")
    boxes_path = Path(str(prefix) + f"bbox__{image_id}.txt")
    label_path = Path(str(prefix) + f"label__{image_id}.png")
    raw = np.array(Image.open(image_path))
    assert raw.dtype == np.uint8 and raw.shape == (1024, 1024)
    image = raw.astype(float) / 255
    height, width = image.shape
    yy, xx = np.mgrid[:height, :width]
    grid = np.column_stack((yy.ravel(), xx.ravel()))
    boxes = np.loadtxt(boxes_path, ndmin=2)
    assert boxes.shape[1] == 5 and np.all(boxes[:, 0] == 0)
    assert np.all((boxes[:, 1:] >= 0) & (boxes[:, 1:] <= 1))
    # YOLO centers use pixel-edge coordinates; integer array indices denote pixel centers.
    truth = boxes[:, [2, 1]] * [height, width] - 0.5
    palette = np.array(Image.open(label_path))
    palette_counts = {}
    for channel, color in [(1, "green"), (2, "blue")]:
        components, number = label(palette[:, :, channel] == 255)
        centers = np.array(center_of_mass(components > 0, components, range(1, number+1)))
        distances = cKDTree(truth).query(centers)[0]
        palette_counts[color] = dict(components=number,
            max_nearest_box_error_px=float(distances.max()) if number else None)
    # Supplied boxes describe connected foreground regions, including touching colors.
    union_components, union_count = label(palette.max(axis=2) > 0)
    union_centers = []
    union_sizes = []
    for region in find_objects(union_components):
        union_centers.append([(region[0].start+region[0].stop-1)/2,
                              (region[1].start+region[1].stop-1)/2])
        union_sizes.append([region[0].stop-region[0].start, region[1].stop-region[1].start])
    box_distances = np.linalg.norm(np.array(union_centers)[:, None] - truth[None, :], axis=2)
    ui, bi = linear_sum_assignment(box_distances)
    max_box_error = float(box_distances[ui, bi].max())
    assert union_count == len(truth) and max_box_error < 0.002
    assert np.max(np.abs(np.array(union_sizes)[ui] - boxes[bi][:, [4, 3]] * [height, width])) < 0.002
    audits.append(dict(image_id=image_id, original_parent=None, acquisition_sequence=None,
        official_split=None, role="diagnostic_only_no_training", box_count=len(truth),
        palette=palette_counts, union_components=union_count, max_union_box_center_error_px=max_box_error,
        sha256_image=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        sha256_boxes=hashlib.sha256(boxes_path.read_bytes()).hexdigest(),
        sha256_label=hashlib.sha256(label_path.read_bytes()).hexdigest()))
    for count in counts:
        saved_mask = np.load(mask_root / f"k{count}.npz")
        indices = saved_mask["indices"]
        mask_hash = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
        record = manifest["masks"][[m["pixels_per_block"] for m in manifest["masks"]].index(count)]
        assert mask_hash == record["sha256_indices"]
        coords = grid[indices]
        values = image.ravel()[indices].copy()
        observation_hash = hashlib.sha256(indices.tobytes() + values.astype("<f8").tobytes()).hexdigest()
        np.savez_compressed(out / f"measurements_image{image_id}_k{count}.npz",
                            coordinates_yx=coords, values=values, shape=image.shape, indices=indices)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0].scatter(truth[:, 1], truth[:, 0], s=10, facecolors="none", edgecolors="lime", linewidths=.5)
        axes[0].set_title(f"Official WSe2 frame {image_id}: {len(truth)} supplied boxes")
        for method, ax in zip(["direct_sparse", "nearest_reconstruction"], axes[1:]):
            start = perf_counter()
            tree = cKDTree(coords)
            if method == "direct_sparse":
                neighbours = tree.query_ball_point(coords, r=8)
                scores = np.zeros(len(coords))
                for i, nearby in enumerate(neighbours):
                    scores[i] = values[i] - np.median(values[nearby])
                candidates = coords
                display = np.full(image.shape, np.nan)
                display.ravel()[indices] = values
            else:
                nearest = tree.query(grid)[1]
                reconstructed = values[nearest].reshape(image.shape)
                assert np.array_equal(reconstructed.ravel()[indices], values)
                contrast = reconstructed - gaussian_filter(reconstructed, 4)
                peaks = contrast == maximum_filter(contrast, size=5)
                candidates = grid[peaks.ravel()]
                scores = contrast[peaks]
                display = reconstructed
            ranked = np.argsort(-scores, kind="stable")
            selected = []
            selected_scores = []
            blocked = np.zeros((height+2*nms_radius, width+2*nms_radius), dtype=bool)
            for i in ranked:
                if scores[i] < threshold:
                    break
                cy, cx = candidates[i]
                if blocked[cy+nms_radius, cx+nms_radius]:
                    continue
                selected.append([cy, cx])
                selected_scores.append(float(scores[i]))
                blocked[cy:cy+2*nms_radius+1, cx:cx+2*nms_radius+1] |= disk
            predictions = np.array(selected).reshape(-1, 2)
            elapsed = perf_counter() - start
            errors = np.array([])
            matched_indices = np.array([], dtype=int)
            if len(predictions):
                distances = np.linalg.norm(predictions[:, None] - truth[None, :], axis=2)
                cost = np.where(distances <= tolerance, distances, 1e9)
                pi, ti = linear_sum_assignment(cost)
                good = distances[pi, ti] <= tolerance
                errors = distances[pi, ti][good]
                matched_indices = pi[good]
            tp = len(errors)
            row = dict(status="REAL_DIAGNOSTIC_PROVISIONAL_MASK_NO_HELDOUT_SPLIT", image_id=image_id,
                target="all_supplied_class0_boxes_semantics_unverified", method=method,
                pixels_per_8x8=count, fraction=len(indices)/image.size, budget=len(indices),
                mask_sha256=mask_hash, observation_sha256=observation_hash,
                tp=tp, fp=len(predictions)-tp, fn=len(truth)-tp,
                precision=tp/len(predictions) if len(predictions) else 0, recall=tp/len(truth),
                localization_error_px=float(errors.mean()) if tp else None,
                matched_error_sum_px=float(errors.sum()), runtime_seconds=elapsed)
            rows.append(row)
            np.savez_compressed(out / f"predictions_image{image_id}_{method}_k{count}.npz",
                coordinates_yx=predictions, scores=selected_scores, matched_prediction_indices=matched_indices)
            ax.imshow(display, cmap="gray", vmin=0, vmax=1)
            ax.scatter(truth[:, 1], truth[:, 0], s=10, facecolors="none", edgecolors="lime", linewidths=.5)
            if len(predictions):
                ax.scatter(predictions[:, 1], predictions[:, 0], s=5, marker="x", color="red", linewidths=.5)
            ax.set_title(f"{method}\nP={row['precision']:.3f}, R={row['recall']:.3f}")
            assert tp + row["fn"] == len(truth)
            print(f"frame={image_id} k={count} {method}: P={row['precision']:.4f} R={row['recall']:.4f} {elapsed:.3f}s", flush=True)
        assert rows[-1]["observation_sha256"] == rows[-2]["observation_sha256"]
        fig.suptitle(f"REAL DIAGNOSTIC, provisional {count}/64 mask; no official split; tolerance {tolerance}px")
        fig.tight_layout()
        fig.savefig(out / f"cases_image{image_id}_k{count}.png", dpi=160)
        plt.close(fig)
with (out / "metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
(out / "audit.json").write_text(json.dumps(audits, indent=2))
(out / "run.json").write_text(json.dumps(dict(status="REAL_DIAGNOSTIC_ONLY", threshold=threshold,
    normalization="uint8/255; no statistics from unmeasured pixels", tolerance_px=tolerance,
    nms_radius_px=nms_radius, image_ids=image_ids, pixels_per_block=counts,
    official_masks_found=False, official_split_found=False, trained=False, tiled=False,
    annotation_use="scoring/audit/figures only; both supplied palette colors retain class0 box membership",
    timing="one CPU inference run, tree + scoring + NMS + reconstruction if applicable; excludes IO, metrics and plotting",
    numpy=np.__version__), indent=2))
print(f"Saved {len(rows)} rows in {out}")
