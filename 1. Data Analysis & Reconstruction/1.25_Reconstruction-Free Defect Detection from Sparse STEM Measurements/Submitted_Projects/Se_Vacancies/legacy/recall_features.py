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
parser.add_argument("--fresh", action="store_true")
parser.add_argument("--additional", action="store_true")
parser.add_argument("--input-control", action="store_true")
parser.add_argument("--no-lattice", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
config_bytes = (root / "precision_config.json").read_bytes()
config = json.loads(config_bytes)
config_hash = hashlib.sha256(config_bytes).hexdigest()
recall_calibration_hash=None
if args.expanded or args.fresh:
    recall_bytes=(root/"recall_calibration.json").read_bytes()
    recall_calibration=json.loads(recall_bytes)
    assert recall_calibration["selected"] is not None
    assert recall_calibration["config_sha256"]==hashlib.sha256((root/"recall_config.json").read_bytes()).hexdigest()
    recall_calibration_hash=hashlib.sha256(recall_bytes).hexdigest()
frozen_calibration_hash = None
if args.expanded and (root / "precision_calibration.json").exists():
    calibration_bytes = (root / "precision_calibration.json").read_bytes()
    frozen_calibration_hash = hashlib.sha256(calibration_bytes).hexdigest()
    assert json.loads(calibration_bytes)["config_sha256"] == config_hash
image_ids = ["1"]
counts = [13]
if args.sweep:
    image_ids = config["development_frames"]
    counts = [13]
if args.additional:
    image_ids = config["additional_diagnostic_frames"]
    counts = [13]
if args.expanded:
    image_ids = config["expanded_diagnostic_frames"]
    counts = [13]
if args.fresh:
    image_ids = [str(i) for i in range(26,36)]
    counts = [13]
run_name = "fresh" if args.fresh else "expanded" if args.expanded else "additional" if args.additional else "development" if args.sweep else "smoke"
if args.input_control:
    run_name += "_input_control"
if args.no_lattice:
    run_name += "_no_lattice"
out = root / "results" / f"recall_{run_name}"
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
        gate_image=gaussian_filter(background,config["lattice_gate_sigma_px"])
        sites=(gate_image==maximum_filter(gate_image,size=config["lattice_gate_window_px"])) & (background-dc>=config["lattice_gate_min_contrast"])
        border=config["border_exclusion_px"]
        sites[:border]=sites[-border:]=False
        sites[:,:border]=sites[:,-border:]=False
        candidate_coords=np.argwhere(sites)
        sparse_residual=np.zeros(image.shape)
        sparse_residual.ravel()[indices]=residual
        features=[]
        for scale in [1.25,1.5,2,2.5,3]:
            radius=int(4*scale+.5)
            axis=np.arange(-radius,radius+1)
            kernel=np.exp(-axis**2/(2*scale*scale)); kernel/=kernel.sum()
            energy=float(np.sum(kernel**2)**2)
            support=gaussian_filter(mask,scale,mode="constant")
            square=gaussian_filter(mask,scale/np.sqrt(2),mode="constant")*energy
            neff=support**2/np.maximum(square,1e-12)
            deficit=gaussian_filter(sparse_residual,scale,mode="constant")/np.maximum(support,1e-12)
            z=deficit*np.sqrt(neff)/noise_sigma
            z[neff<2]=-np.inf
            features.append(z[sites])
        np.savez_compressed(out/f"features_image{image_id}.npz",coordinates_yx=candidate_coords,
            scores=np.column_stack(features),scales_px=[1.25,1.5,2,2.5,3],observation_sha256=observation_hash)
        # Fresh files need an independently reproduced current direct/harmonic comparator.
        old_role="precision_development" if args.sweep else "precision_expanded"
        old_core_path=root/"results"/old_role/f"candidates_image{image_id}_lattice_site_direct_k13.npz"
        if args.fresh or not old_core_path.exists() or (not args.sweep and not args.expanded):
            for method in ["lattice_site_direct","harmonic_lattice_sites"]:
                start=perf_counter()
                if method=="lattice_site_direct":
                    deficit=gaussian_filter(sparse_residual,sigma,mode="constant")/np.maximum(weight,1e-12)
                else:
                    completion=-gaussian_filter(sparse_residual,sigma,mode="constant")/np.maximum(weight,1e-12)
                    completion.ravel()[indices]=-residual
                    buffer=np.empty_like(completion)
                    cross=np.array([[0.,.25,0.],[.25,0.,.25],[0.,.25,0.]])
                    for iteration in range(config["harmonic_iterations"]):
                        convolve(completion,cross,output=buffer,mode="reflect")
                        buffer.ravel()[indices]=-residual
                        change=float(np.max(np.abs(buffer-completion))) if iteration%10==0 else np.inf
                        completion,buffer=buffer,completion
                        if change<config["harmonic_tolerance"]: break
                    reconstruction=np.clip(background+completion,0,1)
                    reconstruction.ravel()[indices]=values
                    assert np.array_equal(reconstruction.ravel()[indices],values)
                    deficit=gaussian_filter(background-reconstruction,sigma,mode="constant")
                score=deficit/uncertainty
                score[effective<2]=-np.inf
                candidates=np.argwhere(sites & (score>=config["candidate_score_floor"]))
                scores=score[candidates[:,0],candidates[:,1]]
                ranked=np.argsort(-scores,kind="stable")
                selected=[]; selected_scores=[]
                for i in ranked:
                    point=candidates[i]
                    if selected and np.min(np.linalg.norm(np.array(selected)-point,axis=1))<=8: continue
                    selected.append(point); selected_scores.append(float(scores[i]))
                np.savez_compressed(out/f"candidates_image{image_id}_{method}_k13.npz",coordinates_yx=np.array(selected).reshape(-1,2),scores=selected_scores)
        model_records[-1]["total_feature_seconds"]=perf_counter()-common_start
        print(f"{run_name} frame {image_id}: {len(candidate_coords)} measured-only multiscale site features",flush=True)
        (out/"models.json").write_text(json.dumps(model_records,indent=2))
(out/"run.json").write_text(json.dumps(dict(role=run_name,image_ids=image_ids,labels_used=False,
    recall_calibration_sha256=recall_calibration_hash,
    source_config_sha256=config_hash,recall_config_sha256=hashlib.sha256((root/"recall_config.json").read_bytes()).hexdigest(),
    note="Sparse scores only; harmonic actual-image reconstruction used solely by the comparator."),indent=2))
