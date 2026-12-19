"""Cycle 3: Blind multi-bias defect discovery, scale-invariant segmentation, and reliability-flagged tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.feature import blob_log
from skimage.segmentation import watershed

from . import DatasetCube
from .preprocess import compress_current_asinh, masked_row_destripe


@dataclass
class DetectedDefect:
    """Canonical representation of an automatically discovered defect in a DatasetCube."""

    defect_id: str
    centroid_yx_px: Tuple[float, float]
    centroid_yx_nm: Tuple[float, float]
    radius_px: float
    radius_nm: float
    mask: np.ndarray               # bool (H, W) canonical defect footprint
    annulus_mask: np.ndarray       # bool (H, W) local background ring excluding other defects
    salience_peak: float
    topo_height_pm: float
    topo_polarity: str             # 'protrusion', 'depression', or 'flat'
    topo_radius_nm: float
    eccentricity: float
    tracking_table: pd.DataFrame = field(default_factory=pd.DataFrame)


def _robust_anomaly_map(
    img: np.ndarray,
    valid_mask: np.ndarray,
    bg_sigma_px: float,
    zoomed_mode: bool = False,
) -> np.ndarray:
    """Subtract smooth local background (or global plane on zoomed <=15 nm scans) and standardize by noise scale."""
    arr = np.asarray(img, dtype=np.float64)
    if not np.any(valid_mask):
        return np.zeros_like(arr)
    med_val = float(np.median(arr[valid_mask]))
    filled = np.where(valid_mask, arr, med_val)

    if zoomed_mode:
        # On high-mag zoomed scans (e.g. 10x10 nm^2) a single defect fills 30–50% of the FOV:
        # subtracting a small Gaussian erases the defect! Use robust outer-border median & high-freq noise MAD.
        h, w = arr.shape
        border = np.zeros((h, w), dtype=bool)
        bw = max(8, int(0.12 * min(h, w)))
        border[:bw, :] = True
        border[-bw:, :] = True
        border[:, :bw] = True
        border[:, -bw:] = True
        bg_pix = arr[valid_mask & border]
        bg_level = float(np.median(bg_pix)) if bg_pix.size >= 32 else med_val
        resid = arr - bg_level
        # Estimate true measurement noise from local high-frequency residual so huge defect doesn't inflate MAD
        hf = arr - ndimage.gaussian_filter(filled, sigma=4.0)
        hf_valid = hf[valid_mask]
        mad_r = 1.4826 * float(np.median(np.abs(hf_valid - np.median(hf_valid)))) + 1e-12
    else:
        smooth_bg = ndimage.gaussian_filter(filled, sigma=bg_sigma_px)
        resid = arr - smooth_bg
        resid_valid = resid[valid_mask]
        med_r = float(np.median(resid_valid))
        mad_r = 1.4826 * float(np.median(np.abs(resid_valid - med_r))) + 1e-12
        resid = resid - med_r

    z_map = resid / mad_r
    z_map = np.where(valid_mask, z_map, 0.0)
    return z_map


def build_multibias_salience(cube: DatasetCube) -> Tuple[np.ndarray, np.ndarray, Dict[float, np.ndarray]]:
    """Compute repeat-scan-coherent multi-bias electronic salience and consensus topography map.

    Rejects single-scan tip glitches via sign-consistent min(Scan 1, Scan 2) per bias.
    """
    n, h, w = cube.current_trace.shape
    zoomed_mode = cube.scan_size_nm <= 15.0
    bg_sigma_px = max(14.0, 0.14 * min(h, w))

    # Group scan indices by rounded bias
    bias_groups: Dict[float, List[int]] = {}
    for idx, b in enumerate(cube.biases_v):
        bias_groups.setdefault(round(float(b), 3), []).append(idx)

    per_bias_coherence: Dict[float, np.ndarray] = {}
    coherence_stack = []

    for b, indices in sorted(bias_groups.items()):
        z_list = []
        for idx in indices:
            valid = cube.valid_fov_mask & ~(cube.sat_mask_trace[idx] | cube.sat_mask_retrace[idx])
            if np.mean(valid) < 0.35:
                continue
            c_avg = 0.5 * (cube.current_trace[idx] + cube.current_retrace[idx])
            c_comp = compress_current_asinh(c_avg, cube.asinh_scale_a)
            if zoomed_mode:
                # On zoomed 10 nm scans, a single defect spans ~45% of a row; skip aggressive row-median
                # so the defect isn't subtracted from itself, and smooth lightly instead.
                z = _robust_anomaly_map(c_comp, valid, bg_sigma_px=bg_sigma_px, zoomed_mode=True)
                z = ndimage.gaussian_filter(z, sigma=2.5)
            else:
                c_destriped = masked_row_destripe(c_comp, valid_mask=valid)
                z = _robust_anomaly_map(c_destriped, valid, bg_sigma_px=bg_sigma_px, zoomed_mode=False)
                z = ndimage.gaussian_filter(z, sigma=1.2)
            z_list.append(z)

        if not z_list:
            continue

        if len(z_list) >= 2:
            # Sign-consistent repeat minimum kills single-scan transient glitches!
            z0, z1 = z_list[0], z_list[1]
            same_sign = (np.sign(z0) * np.sign(z1)) > 0
            coh = np.where(same_sign, np.minimum(np.abs(z0), np.abs(z1)), 0.0)
        else:
            coh = np.abs(z_list[0])

        per_bias_coherence[b] = coh
        coherence_stack.append(coh)

    if coherence_stack:
        stack = np.stack(coherence_stack, axis=0)
        # Pool top-k active biases so narrow mid-gap resonances visible in only 3-5 biases are preserved!
        k_top = min(5, max(1, stack.shape[0] // 8))
        sorted_stack = np.sort(stack, axis=0)
        elec_salience = np.mean(sorted_stack[-k_top:, :, :], axis=0)
    else:
        elec_salience = np.zeros((h, w), dtype=np.float64)

    # Consensus topography anomaly from median aligned ZSensor
    z_med = np.median(0.5 * (cube.zsensor_trace + cube.zsensor_retrace), axis=0)
    topo_z = _robust_anomaly_map(z_med, cube.valid_fov_mask, bg_sigma_px=bg_sigma_px)
    topo_z = ndimage.gaussian_filter(topo_z, sigma=1.5)

    # Combined salience: electronic primary + modest topography support (also detects insulating defects)
    combined_salience = np.maximum(elec_salience, 0.55 * np.abs(topo_z))
    combined_salience = np.where(cube.valid_fov_mask, combined_salience, 0.0)
    return combined_salience, topo_z, per_bias_coherence


def _compute_eccentricity(mask: np.ndarray) -> float:
    yy, xx = np.nonzero(mask)
    if yy.size < 5:
        return 0.0
    coords = np.column_stack([yy - yy.mean(), xx - xx.mean()])
    cov = np.cov(coords.T)
    eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-12))
    return float(np.sqrt(max(0.0, 1.0 - eigvals[0] / eigvals[1])))


def discover_and_segment_defects(
    cube: DatasetCube,
    snr_threshold: float = 3.2,
    max_defects: int = 8,
) -> Tuple[List[DetectedDefect], np.ndarray, np.ndarray, Dict[float, np.ndarray]]:
    """Blindly discover and segment individual defects without prior locations or bias knowledge."""
    salience, topo_z, per_bias_coherence = build_multibias_salience(cube)
    h, w = salience.shape
    min_dim = min(h, w)

    # Erode valid FOV slightly to avoid edge-interpolation artifacts triggering false blobs
    zoomed_mode = cube.scan_size_nm <= 15.0
    border_margin = max(3, int(0.015 * min_dim)) if zoomed_mode else max(6, int(0.04 * min_dim))
    interior = ndimage.binary_erosion(cube.valid_fov_mask, iterations=border_margin)
    if np.sum(interior) < 0.25 * h * w:
        interior = cube.valid_fov_mask.copy()

    sal_clean = np.where(interior, salience, 0.0)
    max_sal = float(np.max(sal_clean))
    eff_thresh = min(snr_threshold, 2.2) if zoomed_mode else snr_threshold
    if max_sal < eff_thresh:
        return [], salience, topo_z, per_bias_coherence

    # Compress extreme SNR peaks before LoG so one ultra-bright defect cannot suppress weaker neighbors
    sal_for_blob = np.arcsinh(sal_clean / 5.0) * 5.0

    # Scale-invariant multi-scale LoG detection (covers both 85 nm and 10 nm scan sizes!)
    min_sigma = max(4.0, 0.04 * min_dim) if zoomed_mode else max(2.0, 0.015 * min_dim)
    max_sigma = max(24.0, 0.28 * min_dim) if zoomed_mode else max(14.0, 0.14 * min_dim)
    blobs = blob_log(
        sal_for_blob,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        num_sigma=14,
        threshold=max(0.25 * eff_thresh, 0.65) if zoomed_mode else max(0.32 * eff_thresh, 0.9),
        overlap=0.45,
    )

    # Filter blobs by actual peak salience at blob location and keep strongest non-overlapping candidates
    candidates = []
    for y, x, sig in blobs:
        iy, ix = int(round(y)), int(round(x))
        if not interior[iy, ix]:
            continue
        r_cap = 0.34 * min_dim if zoomed_mode else 0.22 * min_dim
        r_est = max(3.0, min(sig * np.sqrt(2.0), r_cap))
        yy, xx = np.ogrid[:h, :w]
        local_disk = ((yy - iy) ** 2 + (xx - ix) ** 2) <= max(4.0, r_est * 0.8) ** 2
        peak_val = float(np.max(sal_clean[local_disk]))
        # Physical floor + relative floor (capped at 24 so one ultra-bright defect never masks a strong neighbor)
        rel_floor = 0.33 * min(max_sal, 24.0)
        min_peak = max(eff_thresh, rel_floor) if zoomed_mode else max(eff_thresh, 4.0, rel_floor)
        if peak_val >= min_peak:
            candidates.append((peak_val, float(y), float(x), float(r_est)))

    # Fallback for zoomed single-defect scan if defect sits close to edge and LoG misses it
    if zoomed_mode and not candidates and max_sal >= eff_thresh:
        py, px = np.unravel_index(int(np.argmax(sal_clean)), (h, w))
        candidates.append((max_sal, float(py), float(px), float(0.18 * min_dim)))

    # Sort descending by salience and enforce minimum center separation
    candidates.sort(key=lambda t: t[0], reverse=True)
    kept = []
    for cand in candidates:
        peak_val, y, x, r_est = cand
        too_close = any(np.hypot(y - ky, x - kx) < 1.15 * max(r_est, kr) for _, ky, kx, kr in kept)
        if not too_close:
            kept.append(cand)
        if len(kept) >= max_defects:
            break

    if not kept:
        return [], salience, topo_z, per_bias_coherence

    # Marker-controlled watershed on salience to obtain crisp, non-overlapping footprints
    markers = np.zeros((h, w), dtype=np.int32)
    for idx, (_, y, x, _) in enumerate(kept, start=1):
        markers[int(round(y)), int(round(x))] = idx

    active_region = sal_clean >= max(eff_thresh * 0.50, 1.1)
    ws_labels = watershed(-sal_clean, markers=markers, mask=active_region)

    # Median topography (in meters) for physical morphology characterization
    z_med_m = np.median(0.5 * (cube.zsensor_trace + cube.zsensor_retrace), axis=0)
    bg_z_m = float(np.median(z_med_m[cube.valid_fov_mask]))

    # Build preliminary union mask of all defects (dilated) so annuli never overlap neighbors
    prelim_masks = []
    for idx, (peak_val, y, x, r_est) in enumerate(kept, start=1):
        m = ws_labels == idx
        if np.sum(m) < 9:
            yy, xx = np.ogrid[:h, :w]
            m = ((yy - y) ** 2 + (xx - x) ** 2) <= max(3.0, r_est) ** 2
        # Refine footprint to half-maximum of salience around this defect to avoid oversized masks
        local_peak = float(np.max(sal_clean[m]))
        tight = m & (sal_clean >= max(eff_thresh * 0.45, 0.45 * local_peak))
        if np.sum(tight) >= 9:
            m = tight
        prelim_masks.append(m)

    union_dilated = np.zeros((h, w), dtype=bool)
    for m in prelim_masks:
        union_dilated |= ndimage.binary_dilation(m, iterations=max(4, int(0.025 * min_dim)))

    defects: List[DetectedDefect] = []
    yy_grid, xx_grid = np.mgrid[:h, :w]

    for idx, ((peak_val, y0, x0, r_est), mask) in enumerate(zip(kept, prelim_masks), start=1):
        # Salience-weighted subpixel centroid
        w_pix = np.maximum(sal_clean[mask], 1e-6)
        cy = float(np.sum(yy_grid[mask] * w_pix) / np.sum(w_pix))
        cx = float(np.sum(xx_grid[mask] * w_pix) / np.sum(w_pix))
        area_px = float(np.sum(mask))
        eq_rad_px = float(np.sqrt(area_px / np.pi))

        # Local annular background ring (1.8r .. 3.6r), excluding other defects & invalid FOV
        dist = np.hypot(yy_grid - cy, xx_grid - cx)
        r_inner = max(eq_rad_px * 1.8, eq_rad_px + 4.0)
        r_outer = max(eq_rad_px * 3.6, r_inner + 8.0)
        annulus = (dist >= r_inner) & (dist <= r_outer) & cube.valid_fov_mask & (~union_dilated)
        if np.sum(annulus) < 30:
            # Expand ring if crowded
            annulus = (dist >= r_inner) & (dist <= r_outer * 1.6) & cube.valid_fov_mask & (~mask)

        # Topography morphology
        ann_z = float(np.median(z_med_m[annulus])) if np.any(annulus) else bg_z_m
        def_z_diff = z_med_m[mask] - ann_z
        # Take extreme (signed) 90th percentile height anomaly
        p90 = float(np.percentile(def_z_diff, 90))
        p10 = float(np.percentile(def_z_diff, 10))
        topo_peak_m = p90 if abs(p90) >= abs(p10) else p10
        topo_height_pm = topo_peak_m * 1e12
        topo_mad_pm = 1.4826 * float(np.median(np.abs(z_med_m[annulus] - ann_z))) * 1e12 if np.any(annulus) else 5.0
        if abs(topo_height_pm) < max(2.0 * topo_mad_pm, 15.0):
            topo_polarity = "flat"
        elif topo_height_pm > 0:
            topo_polarity = "protrusion"
        else:
            topo_polarity = "depression"

        # Estimate topographic radius from FWHM of |z - ann_z| near defect
        local_win = dist <= max(eq_rad_px * 2.5, 10.0)
        z_local_abs = np.abs(z_med_m - ann_z)
        if abs(topo_peak_m) > 1e-12:
            topo_mask = local_win & (z_local_abs >= 0.5 * abs(topo_peak_m))
            topo_rad_px = float(np.sqrt(max(1.0, np.sum(topo_mask)) / np.pi))
        else:
            topo_rad_px = eq_rad_px

        # Skip thin scan-border strip artifacts (eccentricity > 0.92 and weak relative salience)
        ecc = _compute_eccentricity(mask)
        mask_peak = float(np.max(sal_clean[mask]))
        if ecc > 0.92 and mask_peak < 0.55 * max_sal:
            continue

        defects.append(
            DetectedDefect(
                defect_id=f"D{len(defects) + 1}",
                centroid_yx_px=(cy, cx),
                centroid_yx_nm=(cy * cube.pixel_size_nm, cx * cube.pixel_size_nm),
                radius_px=eq_rad_px,
                radius_nm=eq_rad_px * cube.pixel_size_nm,
                mask=mask,
                annulus_mask=annulus,
                salience_peak=mask_peak,
                topo_height_pm=topo_height_pm,
                topo_polarity=topo_polarity,
                topo_radius_nm=topo_rad_px * cube.pixel_size_nm,
                eccentricity=ecc,
            )
        )

    # Run per-scan tracking and reliability flagging across all biases
    for defect in defects:
        defect.tracking_table = track_defect_across_biases(cube, defect)

    return defects, salience, topo_z, per_bias_coherence


def track_defect_across_biases(cube: DatasetCube, defect: DetectedDefect) -> pd.DataFrame:
    """Track one globally drift-locked defect across all scans and flag unreliable/blind biases."""
    n, h, w = cube.current_trace.shape
    cy0, cx0 = defect.centroid_yx_px
    yy, xx = np.mgrid[:h, :w]
    search_r = max(defect.radius_px * 1.6, 6.0)
    search_win = ((yy - cy0) ** 2 + (xx - cx0) ** 2) <= search_r ** 2

    # First pass: collect per-scan current contrast & saturation metrics
    raw_rows = []
    for i in range(n):
        ct = cube.current_trace[i]
        cr = cube.current_retrace[i]
        c_avg = 0.5 * (ct + cr)
        sat_t = cube.sat_mask_trace[i]
        sat_r = cube.sat_mask_retrace[i]
        sat_any = sat_t | sat_r

        sat_frac_def = float(np.mean(sat_any[defect.mask]))
        unsat_def = defect.mask & (~sat_any)
        unsat_ann = defect.annulus_mask & (~sat_any)

        if np.any(unsat_ann):
            bg_med = float(np.median(c_avg[unsat_ann]))
        else:
            bg_med = float(np.median(c_avg[defect.annulus_mask]))

        # Destripe c_avg locally on wide-field scans (skip aggressive row-destripe on zoomed 10 nm single-defect scans)
        if cube.scan_size_nm <= 15.0:
            c_ds = c_avg
        else:
            c_ds = masked_row_destripe(c_avg, valid_mask=(cube.valid_fov_mask & (~sat_any)), n_iter=2)
        if np.any(unsat_ann):
            ds_bg_med = float(np.median(c_ds[unsat_ann]))
            bg_mad = 1.4826 * float(np.median(np.abs(c_ds[unsat_ann] - ds_bg_med))) + cube.noise_floor_a * 0.25
        else:
            ds_bg_med = 0.0
            bg_mad = cube.noise_floor_a

        if np.any(unsat_def):
            diff_vals = c_ds[unsat_def] - ds_bg_med
            def_mean_diff = float(np.mean(diff_vals))
            def_peak_diff = float(diff_vals[np.argmax(np.abs(diff_vals))])
            snr = abs(def_mean_diff) / max(bg_mad / np.sqrt(max(1, diff_vals.size) * 0.25), cube.noise_floor_a)
            peak_snr = abs(def_peak_diff) / max(bg_mad, cube.noise_floor_a)
            tr_diff = float(np.median(np.abs(ct[unsat_def] - cr[unsat_def]))) / (max(bg_mad, cube.noise_floor_a) + 0.15 * abs(def_mean_diff))
        else:
            def_mean_diff = float(np.mean(c_avg[defect.mask]) - bg_med)
            snr = 0.0
            peak_snr = 0.0
            tr_diff = 0.0

        # Local centroid refinement when signal is visible and unsaturated
        if sat_frac_def < 0.20 and peak_snr >= 2.5:
            local_sig = np.abs(c_ds - ds_bg_med) * (search_win & (~sat_any))
            thresh = 0.5 * float(np.max(local_sig))
            w_loc = np.where(local_sig >= thresh, local_sig, 0.0)
            w_sum = float(np.sum(w_loc))
            if w_sum > 0:
                cy_loc = float(np.sum(yy * w_loc) / w_sum)
                cx_loc = float(np.sum(xx * w_loc) / w_sum)
            else:
                cy_loc, cx_loc = cy0, cx0
            tracking_mode = "local_refined"
        else:
            cy_loc, cx_loc = cy0, cx0
            tracking_mode = "drift_locked"

        local_shift_nm = float(np.hypot(cy_loc - cy0, cx_loc - cx0) * cube.pixel_size_nm)

        # Estimate bias-dependent electronic spatial radius (charge halo!)
        if sat_frac_def < 0.20 and peak_snr >= 3.0:
            local_sig = np.abs(c_ds - ds_bg_med) * (search_win & (~sat_any))
            peak_loc = float(np.max(local_sig))
            r_elec_px = float(np.sqrt(max(1.0, np.sum(local_sig >= 0.5 * peak_loc)) / np.pi))
            r_elec_nm = r_elec_px * cube.pixel_size_nm
        else:
            r_elec_nm = np.nan

        raw_rows.append(
            {
                "scan_index": i,
                "bias_v": float(cube.biases_v[i]),
                "repeat_id": int(cube.repeat_ids[i]),
                "cy_px": cy_loc,
                "cx_px": cx_loc,
                "local_shift_nm": local_shift_nm,
                "tracking_mode": tracking_mode,
                "def_excess_a": def_mean_diff,
                "bg_median_a": bg_med,
                "bg_noise_a": bg_mad,
                "snr": float(snr),
                "peak_snr": float(peak_snr),
                "sat_fraction": sat_frac_def,
                "tr_discrepancy": float(tr_diff),
                "r_elec_nm": r_elec_nm,
            }
        )

    df = pd.DataFrame(raw_rows)

    # Second pass: compute repeat-scan discrepancy per bias & assign explicit reliability status flags
    rep_disc = np.zeros(len(df), dtype=np.float64)
    for b, grp in df.groupby("bias_v"):
        if len(grp) >= 2:
            vals = grp["def_excess_a"].values
            noises = grp["bg_noise_a"].values
            diff = abs(vals[0] - vals[1])
            scale = np.mean(noises) + 0.20 * np.mean(np.abs(vals)) + cube.noise_floor_a
            rep_disc[grp.index] = diff / max(scale, 1e-15)
    df["repeat_discrepancy"] = rep_disc

    statuses = []
    confidences = []
    for _, row in df.iterrows():
        if row["sat_fraction"] >= 0.15:
            status = "SATURATED_CLIPPED"
            conf = max(0.05, 0.35 * (1.0 - row["sat_fraction"]))
        elif row["repeat_discrepancy"] > 3.5 or row["tr_discrepancy"] > 4.0:
            status = "UNRELIABLE_ARTIFACT"
            conf = 0.15
        elif row["snr"] < 1.5 and row["peak_snr"] < 2.2:
            status = "INDISTINGUISHABLE_BLIND"
            conf = float(np.clip(row["snr"] / 3.0, 0.1, 0.4))
        elif row["snr"] < 3.0:
            status = "WEAK_SIGNAL"
            conf = float(np.clip(0.45 + 0.12 * row["snr"], 0.45, 0.78))
        else:
            status = "RELIABLE"
            conf = float(np.clip(0.80 + 0.04 * min(row["snr"], 5.0), 0.80, 0.99))
        statuses.append(status)
        confidences.append(conf)

    df["reliability_flag"] = statuses
    df["confidence_score"] = confidences
    return df
