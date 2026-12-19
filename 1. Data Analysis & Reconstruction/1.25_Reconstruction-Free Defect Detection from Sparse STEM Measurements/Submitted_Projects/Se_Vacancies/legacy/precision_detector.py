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
from scipy.ndimage import convolve, gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sweep", action="store_true")
parser.add_argument("--expanded", action="store_true")
parser.add_argument("--additional", action="store_true")
parser.add_argument("--input-control", action="store_true")
parser.add_argument("--no-lattice", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
config_bytes = (root / "precision_config.json").read_bytes()
config = json.loads(config_bytes)
config_hash = hashlib.sha256(config_bytes).hexdigest()
frozen_calibration_hash = None
if args.expanded:
    calibration_bytes = (root / "precision_calibration.json").read_bytes()
    frozen_calibration_hash = hashlib.sha256(calibration_bytes).hexdigest()
    assert json.loads(calibration_bytes)["config_sha256"] == config_hash
image_ids = ["1"]
counts = [6]
if args.sweep:
    image_ids = config["development_frames"]
    counts = config["pixels_per_block"]
if args.additional:
    image_ids = config["additional_diagnostic_frames"]
    counts = config["pixels_per_block"]
if args.expanded:
    image_ids = config["expanded_diagnostic_frames"]
    counts = config["pixels_per_block"]
run_name = "expanded" if args.expanded else "additional" if args.additional else "development" if args.sweep else "smoke"
if args.input_control:
    run_name += "_input_control"
if args.no_lattice:
    run_name += "_no_lattice"
out = root / "results" / f"precision_{run_name}"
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
        feature_start = perf_counter()
        gate_image = gaussian_filter(background, config["lattice_gate_sigma_px"])
        lattice_sites = (gate_image == maximum_filter(gate_image, size=config["lattice_gate_window_px"]))
        lattice_sites &= background-dc >= config["lattice_gate_min_contrast"]
        sparse_residual = np.zeros(image.shape)
        sparse_residual.ravel()[indices] = residual
        direct_deficit = gaussian_filter(sparse_residual, sigma, mode="constant")/np.maximum(weight, 1e-12)
        common_seconds += perf_counter()-feature_start
        for method in ["legacy_direct", "lattice_site_direct", "nearest_lattice_sites", "harmonic_lattice_sites"]:
            start = perf_counter()
            reconstruction_rmse = None
            reconstruction_psnr = None
            iterations = 0
            if method in ["legacy_direct", "lattice_site_direct"]:
                deficit = direct_deficit.copy()
            elif method == "nearest_lattice_sites":
                nearest = cKDTree(coords).query(grid)[1]
                reconstruction = values[nearest].reshape(image.shape)
                assert np.array_equal(reconstruction.ravel()[indices], values)
                deficit = gaussian_filter(background-reconstruction, sigma, mode="constant")
            else:
                # Reconstruct actual intensity using a periodic prior plus harmonic residual completion.
                # Every update reimposes the exact measured residual; no labels or reference pixels enter.
                completion = -direct_deficit.copy()
                completion.ravel()[indices] = -residual
                buffer = np.empty_like(completion)
                cross = np.array([[0., .25, 0.], [.25, 0., .25], [0., .25, 0.]])
                for iteration in range(config["harmonic_iterations"]):
                    convolve(completion, cross, output=buffer, mode="reflect")
                    buffer.ravel()[indices] = -residual
                    change = float(np.max(np.abs(buffer-completion))) if iteration % 10 == 0 else np.inf
                    completion, buffer = buffer, completion
                    iterations = iteration+1
                    if change < config["harmonic_tolerance"]:
                        break
                reconstruction = np.clip(background+completion, 0, 1)
                reconstruction.ravel()[indices] = values
                assert np.array_equal(reconstruction.ravel()[indices], values)
                deficit = gaussian_filter(background-reconstruction, sigma, mode="constant")
            score = deficit/uncertainty
            score[effective < config["minimum_effective_observations"]] = -np.inf
            border = config["border_exclusion_px"]
            score[:border] = score[-border:] = -np.inf
            score[:, :border] = score[:, -border:] = -np.inf
            if method == "legacy_direct":
                peaks = score == maximum_filter(score, size=5)
            else:
                peaks = lattice_sites.copy()
            peaks &= score >= config["candidate_score_floor"]
            candidates = np.argwhere(peaks)
            candidate_scores = score[peaks]
            ranked = np.argsort(-candidate_scores, kind="stable")
            radius = config["nms_radius_px"]
            dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1]
            disk = dy*dy+dx*dx <= radius*radius
            blocked = np.zeros((height+2*radius, width+2*radius), dtype=bool)
            selected = []
            selected_scores = []
            for i in ranked:
                cy, cx = candidates[i]
                if blocked[cy+radius, cx+radius]:
                    continue
                selected.append([cy, cx])
                selected_scores.append(float(candidate_scores[i]))
                blocked[cy:cy+2*radius+1, cx:cx+2*radius+1] |= disk
            predictions = np.array(selected).reshape(-1, 2)
            method_seconds = perf_counter()-start
            # Full reference pixels are used for reconstruction scoring only, after inference.
            if method in ["nearest_lattice_sites", "harmonic_lattice_sites"]:
                unknown = mask == 0
                reconstruction_rmse = float(np.sqrt(np.mean((reconstruction[unknown]-reference_image[unknown])**2)))
                reconstruction_psnr = float(-20*np.log10(reconstruction_rmse))
            np.savez_compressed(out / f"candidates_image{image_id}_{method}_k{count}.npz",
                coordinates_yx=predictions, scores=selected_scores)
            rows.append(dict(role=run_name, image_id=image_id, method=method, pixels_per_8x8=count,
                fraction=count/64, budget=len(indices), candidates=len(predictions),
                observation_sha256=observation_hash, config_sha256=config_hash,
                frozen_calibration_sha256=frozen_calibration_hash,
                background_fit_seconds=common_seconds, readout_seconds=method_seconds,
                runtime_seconds=common_seconds+method_seconds, harmonic_iterations=iterations,
                unknown_pixel_rmse=reconstruction_rmse, unknown_pixel_psnr_db=reconstruction_psnr))
            print(f"{run_name} frame={image_id} k={count} {method}: {len(predictions)} candidates, {common_seconds+method_seconds:.2f}s, RMSE={reconstruction_rmse}", flush=True)
        # Incremental checkpoint supports inspection and restarting without losing completed cases.
        with (out / "inference.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (out / "models.json").write_text(json.dumps(model_records, indent=2))
(out / "run.json").write_text(json.dumps(dict(config=config, config_sha256=config_hash, role=run_name,
    frozen_calibration_sha256=frozen_calibration_hash,
    image_ids=image_ids, official_split=None, labels_opened_during_inference=False,
    full_reference_use="selected measurements and post-inference reconstruction scoring only",
    note="Lattice-site candidate gate and harmonic actual-image reconstruction; provisional whole-frame diagnostics, no acquisition independence claimed."), indent=2))
print(f"Saved {len(rows)} inference records to {out}")
