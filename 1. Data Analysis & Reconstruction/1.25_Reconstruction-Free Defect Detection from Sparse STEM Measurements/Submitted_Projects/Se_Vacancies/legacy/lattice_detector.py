"""Lattice-deficit inference from measured pixels versus matched nearest reconstruction."""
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
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sweep", action="store_true")
parser.add_argument("--additional", action="store_true")
parser.add_argument("--input-control", action="store_true")
parser.add_argument("--no-lattice", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
config_bytes = (root / "lattice_config.json").read_bytes()
config = json.loads(config_bytes)
config_hash = hashlib.sha256(config_bytes).hexdigest()
image_ids = ["1"]
counts = [6]
if args.sweep:
    image_ids = config["development_frames"]
    counts = config["pixels_per_block"]
if args.additional:
    image_ids = config["additional_diagnostic_frames"]
    counts = config["pixels_per_block"]
run_name = "additional" if args.additional else "development" if args.sweep else "smoke"
if args.input_control:
    run_name += "_input_control"
if args.no_lattice:
    run_name += "_no_lattice"
out = root / "results" / f"lattice_{run_name}"
out.mkdir(parents=True, exist_ok=True)
rows = []
model_records = []
for image_id in image_ids:
    image_path = root / "data" / f"atomic_defects__WSe2__image__{image_id}.png"
    image = np.array(Image.open(image_path)).astype(float)/255
    assert image.shape == (1024, 1024)
    reference_image = image.copy()
    height, width = image.shape
    yy, xx = np.mgrid[:height, :width]
    grid = np.column_stack((yy.ravel(), xx.ravel()))
    fy, fx = np.meshgrid(np.fft.fftfreq(height), np.fft.fftfreq(width), indexing="ij")
    frequency_radius = np.hypot(fy, fx)
    for count in counts:
        image = reference_image
        mask_data = np.load(root / "masks" / "provisional_block8_seed125" / f"k{count}.npz")
        indices = mask_data["indices"]
        coords = grid[indices]
        values = image.ravel()[indices].copy()
        if args.input_control:
            # Metamorphic test: arbitrary unobserved pixels must not affect inference.
            rng = np.random.default_rng(9125)
            perturbed = rng.random(image.shape)
            perturbed.ravel()[indices] = values
            image = perturbed
        observation_hash = hashlib.sha256(indices.astype("<i8").tobytes() + values.astype("<f8").tobytes()).hexdigest()
        mask = np.zeros(image.shape)
        mask.ravel()[indices] = 1
        observed = np.zeros(image.shape)
        observed.ravel()[indices] = values
        # Physical background model: local Bragg amplitudes fitted only to measured values.
        # The ideal periodic background is not a reconstruction of the actual defect image.
        common_start = perf_counter()
        mean = float(values.mean())
        centered = observed - mean*mask
        spectrum = np.abs(np.fft.fft2(centered))
        allowed = (frequency_radius >= config["frequency_min_cycles_per_px"]) & (frequency_radius <= config["frequency_max_cycles_per_px"])
        allowed &= (fy > 0) | ((fy == 0) & (fx > 0))
        spectrum[~allowed] = 0
        frequencies = []
        for peak in range(config["frequency_pairs"]):
            py, px = np.unravel_index(np.argmax(spectrum), spectrum.shape)
            frequencies.append([float(fy[py, px]), float(fx[py, px])])
            distance_y = np.minimum(np.abs(np.arange(height)-py), height-np.abs(np.arange(height)-py))
            distance_x = np.minimum(np.abs(np.arange(width)-px), width-np.abs(np.arange(width)-px))
            spectrum[(distance_y[:, None]**2 + distance_x[None, :]**2) <= config["peak_separation_bins"]**2] = 0
        density = gaussian_filter(mask, config["background_sigma_px"], mode="reflect")
        dc = gaussian_filter(observed, config["background_sigma_px"], mode="reflect")/np.maximum(density, 1e-12)
        background = dc.copy()
        if args.no_lattice:
            frequencies = []
        for qy, qx in frequencies:
            carrier = np.exp(2j*np.pi*(qy*yy + qx*xx))
            amplitude = gaussian_filter((observed-dc*mask)*carrier.conj(), config["background_sigma_px"], mode="reflect")/np.maximum(density, 1e-12)
            background += 2*np.real(amplitude*carrier)
        residual = background.ravel()[indices] - values
        noise_sigma = max(float(1.4826*np.median(np.abs(residual-np.median(residual)))), 1/255)
        sigma = config["deficit_sigma_px"]
        kernel_radius = int(4*sigma+.5)
        axis = np.arange(-kernel_radius, kernel_radius+1)
        kernel = np.exp(-axis**2/(2*sigma*sigma))
        kernel /= kernel.sum()
        kernel_energy = float(np.sum(kernel**2)**2)
        weight = gaussian_filter(mask, sigma, mode="constant")
        weight_squared = gaussian_filter(mask, sigma/np.sqrt(2), mode="constant")*kernel_energy
        effective = weight**2/np.maximum(weight_squared, 1e-12)
        uncertainty = noise_sigma/np.sqrt(np.maximum(effective, 1e-12))
        common_seconds = perf_counter()-common_start
        model_records.append(dict(image_id=image_id, pixels_per_block=count, frequencies_yx=frequencies,
            noise_sigma=noise_sigma, background_fit_seconds=common_seconds, observation_sha256=observation_hash))
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"Official WSe2 frame {image_id}")
        for method, ax in zip(["sparse_lattice_deficit", "nearest_then_lattice_deficit"], axes[1:]):
            start = perf_counter()
            if method == "sparse_lattice_deficit":
                sparse_residual = np.zeros(image.shape)
                sparse_residual.ravel()[indices] = residual
                deficit = gaussian_filter(sparse_residual, sigma, mode="constant")/np.maximum(weight, 1e-12)
            else:
                nearest = cKDTree(coords).query(grid)[1]
                reconstruction = values[nearest].reshape(image.shape)
                assert np.array_equal(reconstruction.ravel()[indices], values)
                deficit = gaussian_filter(background-reconstruction, sigma, mode="constant")
            score = deficit/uncertainty
            score[effective < config["minimum_effective_observations"]] = -np.inf
            border = config["border_exclusion_px"]
            score[:border] = score[-border:] = -np.inf
            score[:, :border] = score[:, -border:] = -np.inf
            peaks = (score == maximum_filter(score, size=5)) & (score >= config["score_threshold"])
            candidates = np.argwhere(peaks)
            scores = score[peaks]
            order = np.argsort(-scores, kind="stable")
            radius = config["nms_radius_px"]
            dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
            disk = dy*dy + dx*dx <= radius*radius
            blocked = np.zeros((height+2*radius, width+2*radius), dtype=bool)
            selected = []
            selected_scores = []
            for i in order:
                cy, cx = candidates[i]
                if blocked[cy+radius, cx+radius]:
                    continue
                selected.append([cy, cx])
                selected_scores.append(float(scores[i]))
                blocked[cy:cy+2*radius+1, cx:cx+2*radius+1] |= disk
            predictions = np.array(selected).reshape(-1, 2)
            method_seconds = perf_counter()-start
            # Labels are first opened after inference. No target coordinates enter the model.
            boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
            truth = boxes[:, [2, 1]] * [height, width] - 0.5
            errors = np.array([])
            matched_predictions = np.array([], dtype=int)
            matched_truth = np.array([], dtype=int)
            if len(predictions):
                distances = np.linalg.norm(predictions[:, None]-truth[None, :], axis=2)
                pi, ti = linear_sum_assignment(np.where(distances <= config["matching_tolerance_px"], distances, 1e9))
                good = distances[pi, ti] <= config["matching_tolerance_px"]
                errors = distances[pi, ti][good]
                matched_predictions, matched_truth = pi[good], ti[good]
            tp = len(errors)
            row = dict(status="PROVISIONAL_NO_OFFICIAL_SPLIT", role=run_name, image_id=image_id,
                method=method, fraction=count/64, pixels_per_8x8=count, budget=len(indices),
                observation_sha256=observation_hash, config_sha256=config_hash,
                tp=tp, fp=len(predictions)-tp, fn=len(truth)-tp,
                precision=tp/len(predictions) if len(predictions) else 0, recall=tp/len(truth),
                localization_error_px=float(errors.mean()) if tp else None, matched_error_sum_px=float(errors.sum()),
                background_fit_seconds=common_seconds, readout_seconds=method_seconds,
                runtime_seconds=common_seconds+method_seconds)
            rows.append(row)
            np.savez_compressed(out / f"predictions_image{image_id}_{method}_k{count}.npz",
                coordinates_yx=predictions, scores=selected_scores, matched_prediction_indices=matched_predictions,
                matched_truth_indices=matched_truth, errors_px=errors)
            ax.imshow(score, cmap="magma", vmin=0, vmax=6)
            ax.scatter(truth[:, 1], truth[:, 0], s=8, facecolors="none", edgecolors="cyan", linewidths=.5)
            if len(predictions):
                ax.scatter(predictions[:, 1], predictions[:, 0], s=6, marker="x", color="lime", linewidths=.5)
            ax.set_title(f"{method}\nP={row['precision']:.3f}, R={row['recall']:.3f}")
            print(f"frame={image_id} k={count} {method} TP={tp} FP={row['fp']} P={row['precision']:.3f} R={row['recall']:.3f}", flush=True)
        assert rows[-1]["observation_sha256"] == rows[-2]["observation_sha256"]
        fig.suptitle(f"PROVISIONAL lattice deficit; {count}/64 measured; no official split")
        fig.tight_layout()
        fig.savefig(out / f"cases_image{image_id}_k{count}.png", dpi=130)
        plt.close(fig)
with (out / "metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
(out / "models.json").write_text(json.dumps(model_records, indent=2))
(out / "run.json").write_text(json.dumps(dict(config=config, config_sha256=config_hash,
    role=run_name, image_ids=image_ids, trained_on_labels=False, official_split=None,
    input_control=args.input_control, no_lattice=args.no_lattice,
    target="all supplied class0 defect-related boxes; RGB subtype names unresolved",
    note="Direct readout filters measured residuals into a defect score, not a completed actual image. Shared spatially varying periodic background is a physical nuisance model fitted to measurements; it is evaluated on a grid. Comparator completes actual intensity by nearest interpolation. Shared model cost is charged to both methods. Score is heuristic, not calibrated probability or p-value."), indent=2))
print(f"Saved {len(rows)} rows to {out}")
