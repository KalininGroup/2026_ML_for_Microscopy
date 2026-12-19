"""Cycle 8A: Physics-realistic 8-channel synthetic cAFM benchmark generator & ground-truth evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy import ndimage

from . import ScanFrame


@dataclass
class PlantedDefectGT:
    """Ground-truth specification of a synthetic defect for quantitative validation."""

    name: str
    cy_px: float
    cx_px: float
    radius_px: float
    topo_height_m: float
    midgap_peaks: List[Tuple[float, float, float]]  # list of (v_center_v, sigma_v, peak_didv_s)
    band_enhancement: float                          # >1 conductive, <1 insulating
    hysteresis_shift_v: float = 0.0


@dataclass
class SyntheticBenchmark:
    """Complete synthetic cAFM sweep with exact ground truth for drift, defects, and dI/dV."""

    material: str
    scan_size_nm: float
    frames_fwd: List[ScanFrame]
    frames_rev: List[ScanFrame]
    true_drift_fwd_px: np.ndarray     # (N, 2) shift applied to sample (so aligning shift = -true_drift)
    true_drift_rev_px: np.ndarray
    true_tr_shift_px: Tuple[float, float]
    true_v_vbm: float
    true_v_cbm: float
    defects_gt: List[PlantedDefectGT]
    glitch_scan_indices: List[int]


def _band_edge_current(v: float, v_vbm: float, v_cbm: float, i_scale: float = 2.0e-9) -> float:
    """Smooth exponential tunneling current outside the semiconductor bandgap."""
    c_pos = i_scale * np.log1p(np.exp((v - v_cbm) / 0.16)) * 0.65
    c_neg = -i_scale * 0.75 * np.log1p(np.exp((v_vbm - v) / 0.18)) * 0.65
    ohmic_leak = 2.5e-12 * v
    return float(c_pos + c_neg + ohmic_leak)


def _defect_midgap_current(v: float, peaks: List[Tuple[float, float, float]]) -> float:
    """Integrated current from localized Gaussian mid-gap dI/dV states (erf integral anchored at V=0)."""
    from scipy.special import erf

    total = 0.0
    for vc, sig, g_amp in peaks:
        # Integral of g_amp * exp(-0.5 * ((u - vc)/sig)^2) du from 0 to v
        pref = g_amp * sig * np.sqrt(np.pi / 2.0)
        total += pref * (erf((v - vc) / (np.sqrt(2.0) * sig)) - erf((0.0 - vc) / (np.sqrt(2.0) * sig)))
    return float(total)


def generate_synthetic_cafm_benchmark(
    material: str = "MoS2",
    img_size: int = 128,
    seed: int = 42,
    rail_current_a: float = 20e-9,
) -> SyntheticBenchmark:
    """Generate physics-realistic forward & reverse 8-channel cAFM sweeps with known ground truth.

    Supports both 'MoS2' (n-type, 85 nm) and 'WSe2' (p-type transferability test, 20 nm).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:img_size, :img_size]

    if material.upper() == "WSE2":
        scan_size_nm = 20.0
        v_vbm, v_cbm = -0.75, 1.15
        defects_gt = [
            PlantedDefectGT(
                name="WSe2_Acceptor_VSe",
                cy_px=0.42 * img_size,
                cx_px=0.45 * img_size,
                radius_px=0.065 * img_size,
                topo_height_m=-1.2e-10,
                midgap_peaks=[(-0.30, 0.16, 2.2e-9)],
                band_enhancement=1.6,
                hysteresis_shift_v=0.04,
            ),
            PlantedDefectGT(
                name="WSe2_Donor_Impurity",
                cy_px=0.68 * img_size,
                cx_px=0.62 * img_size,
                radius_px=0.055 * img_size,
                topo_height_m=1.9e-10,
                midgap_peaks=[(0.55, 0.15, 1.8e-9)],
                band_enhancement=1.4,
                hysteresis_shift_v=0.08,
            ),
        ]
    else:
        # Default: MoS2 85 nm benchmark with 3 distinct defect classes!
        scan_size_nm = 85.0
        v_vbm, v_cbm = -1.15, 0.95
        defects_gt = [
            PlantedDefectGT(
                name="MoS2_Unoccupied_MidGap_VS",
                cy_px=0.35 * img_size,
                cx_px=0.38 * img_size,
                radius_px=0.055 * img_size,
                topo_height_m=-1.4e-10,  # -140 pm depression
                midgap_peaks=[(0.42, 0.15, 2.6e-9)],
                band_enhancement=1.7,
                hysteresis_shift_v=0.03,
            ),
            PlantedDefectGT(
                name="MoS2_Occupied_MidGap_Impurity",
                cy_px=0.66 * img_size,
                cx_px=0.62 * img_size,
                radius_px=0.060 * img_size,
                topo_height_m=2.1e-10,   # +210 pm protrusion
                midgap_peaks=[(-0.55, 0.17, 2.4e-9)],
                band_enhancement=1.5,
                hysteresis_shift_v=0.14,
            ),
            PlantedDefectGT(
                name="MoS2_Insulating_Adsorbate",
                cy_px=0.34 * img_size,
                cx_px=0.70 * img_size,
                radius_px=0.050 * img_size,
                topo_height_m=3.2e-10,   # +320 pm protrusion
                midgap_peaks=[],
                band_enhancement=0.25,   # suppresses current!
                hysteresis_shift_v=0.0,
            ),
        ]

    # Build rich, realistic bias-invariant sample topography (terrace roughness + nanoscale landmarks)
    raw_noise = rng.normal(0.0, 1.0, (img_size, img_size))
    topo_base = (
        ndimage.gaussian_filter(raw_noise, sigma=3.5) * 4.5e-11
        + ndimage.gaussian_filter(rng.normal(0.0, 1.0, (img_size, img_size)), sigma=1.4) * 1.8e-11
    )
    # Add subtle atomic step edge
    topo_base += 0.8e-10 * (1.0 / (1.0 + np.exp(-(xx - 0.18 * img_size) / 2.2)))

    # Add planted defect topographic footprints
    defect_profiles = []
    for d in defects_gt:
        r2 = ((yy - d.cy_px) ** 2 + (xx - d.cx_px) ** 2) / (d.radius_px ** 2)
        prof = np.exp(-0.5 * r2)
        topo_base += d.topo_height_m * prof
        defect_profiles.append(prof)

    # Create 41 biases x 2 repeats = 82 scans for forward (+2 -> -2V) and reverse (-2 -> +2V)
    biases_fwd_unique = np.round(np.linspace(2.0, -2.0, 41), 2)
    biases_rev_unique = biases_fwd_unique[::-1]

    def _build_sweep(unique_biases: np.ndarray, is_reverse: bool, seed_offset: int) -> Tuple[List[ScanFrame], np.ndarray, List[int]]:
        r_local = np.random.default_rng(seed + seed_offset)
        n_scans = len(unique_biases) * 2
        t = np.linspace(0.0, 1.0, n_scans)
        # Smooth nonlinear thermal drift (~14 px total) + small stochastic jitter
        drift_y = 9.5 * np.sin(1.4 * np.pi * t) + 5.0 * t + r_local.normal(0.0, 0.18, n_scans)
        drift_x = -8.0 * (1.0 - np.exp(-2.2 * t)) + 3.5 * np.cos(1.1 * np.pi * t) + r_local.normal(0.0, 0.18, n_scans)
        true_drift = np.column_stack([drift_y, drift_x])
        true_drift -= np.median(true_drift, axis=0, keepdims=True)

        tr_shift = (0.35, -2.4)  # realistic fast-axis Trace↔Retrace piezo hysteresis!
        glitch_indices = [17, 53]  # two single-scan random tip glitches (one per repeat pair)
        frames: List[ScanFrame] = []
        pixel_size_nm = scan_size_nm / float(img_size)

        scan_idx = 0
        for b_val in unique_biases:
            for rep in range(2):
                dy, dx = float(true_drift[scan_idx, 0]), float(true_drift[scan_idx, 1])

                # Construct clean current map in sample frame
                i_bg_val = _band_edge_current(b_val, v_vbm, v_cbm)
                curr_map = np.full((img_size, img_size), i_bg_val, dtype=np.float64)

                for d, prof in zip(defects_gt, defect_profiles):
                    # Band-edge modulation
                    curr_map += (d.band_enhancement - 1.0) * i_bg_val * prof
                    # Mid-gap resonance (with optional forward/reverse sweep hysteresis shift!)
                    if d.midgap_peaks:
                        shift_v = d.hysteresis_shift_v if is_reverse else 0.0
                        shifted_peaks = [(vc + shift_v, sig, amp) for vc, sig, amp in d.midgap_peaks]
                        i_mg = _defect_midgap_current(b_val, shifted_peaks)
                        # Slight electronic halo wider than topographic radius
                        r2_e = ((yy - d.cy_px) ** 2 + (xx - d.cx_px) ** 2) / ((1.22 * d.radius_px) ** 2)
                        curr_map += i_mg * np.exp(-0.5 * r2_e)

                # Inject single-scan transient tip glitch on glitch_indices to test repeat-scan filtering
                if scan_idx in glitch_indices:
                    gy_g, gx_g = int(0.75 * img_size), int(0.25 * img_size)
                    g_blob = np.exp(-0.5 * (((yy - gy_g) ** 2 + (xx - gx_g) ** 2) / 4.5 ** 2))
                    curr_map += 3.5e-9 * g_blob

                # Apply sample drift (-dy, -dx) so shifting measured image by (+dy, +dx) recovers sample frame
                def _warp(arr, extra_shift=(0.0, 0.0)):
                    return ndimage.shift(arr, (-dy + extra_shift[0], -dx + extra_shift[1]), order=3, mode="nearest")

                # Add subtle plane tilt & line offsets (like real AFM) + sensor noise
                tilt = (1.5e-12 * yy - 2.0e-12 * xx) + r_local.normal(0.0, 8e-12, (img_size, 1))
                z_tr = _warp(topo_base) + tilt + r_local.normal(0.0, 4e-12, (img_size, img_size))
                z_re = _warp(topo_base, (-tr_shift[0], -tr_shift[1])) + tilt + r_local.normal(0.0, 4e-12, (img_size, img_size))

                h_tr = z_tr * 1.03 + r_local.normal(0.0, 5e-12, (img_size, img_size))
                h_re = z_re * 0.98 + r_local.normal(0.0, 5e-12, (img_size, img_size))

                # Deflection is approximately horizontal derivative (feedback error)
                d_tr = np.gradient(z_tr, axis=1) + r_local.normal(0.0, 1.5e-12, (img_size, img_size))
                d_re = -np.gradient(z_re, axis=1) + r_local.normal(0.0, 1.5e-12, (img_size, img_size))

                # Current with pA shot noise + amplifier ±20 nA rail saturation!
                c_tr = np.clip(_warp(curr_map) + r_local.normal(0.0, 1.2e-11, (img_size, img_size)), -rail_current_a, rail_current_a)
                c_re = np.clip(_warp(curr_map, (-tr_shift[0], -tr_shift[1])) + r_local.normal(0.0, 1.2e-11, (img_size, img_size)), -rail_current_a, rail_current_a)

                frames.append(
                    ScanFrame(
                        file_name=f"{material}_syn_{'rev' if is_reverse else 'fwd'}_{scan_idx:04d}.ibw",
                        scan_index=scan_idx,
                        bias_v=float(b_val),
                        repeat_id=rep,
                        scan_size_nm=scan_size_nm,
                        pixel_size_nm=pixel_size_nm,
                        height_trace=h_tr,
                        height_retrace=h_re,
                        deflection_trace=d_tr,
                        deflection_retrace=d_re,
                        zsensor_trace=z_tr,
                        zsensor_retrace=z_re,
                        current_trace=c_tr,
                        current_retrace=c_re,
                        metadata={"Material": material, "Synthetic": "True", "ORCABias": str(b_val)},
                    )
                )
                scan_idx += 1

        return frames, true_drift, glitch_indices

    frames_fwd, drift_fwd, glitches = _build_sweep(biases_fwd_unique, is_reverse=False, seed_offset=10)
    frames_rev, drift_rev, _ = _build_sweep(biases_rev_unique, is_reverse=True, seed_offset=20)

    return SyntheticBenchmark(
        material=material,
        scan_size_nm=scan_size_nm,
        frames_fwd=frames_fwd,
        frames_rev=frames_rev,
        true_drift_fwd_px=drift_fwd,
        true_drift_rev_px=drift_rev,
        true_tr_shift_px=(0.35, -2.4),
        true_v_vbm=v_vbm,
        true_v_cbm=v_cbm,
        defects_gt=defects_gt,
        glitch_scan_indices=glitches,
    )
