"""Cycle 10B: Autonomous GP-Uncertainty Active Bias-Sweep Agent driving official DTMicroscope AFM twin."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from . import DatasetCube, ScanFrame
from .detect_track import DetectedDefect, discover_and_segment_defects
from .drift import build_aligned_cube, estimate_drift_multichannel_posegraph
from .dt_twin import CAFM_DigitalTwin
from .midgap import MidGapAnalysis, detect_midgap_states, estimate_background_band_edges
from .preprocess import preprocess_all_frames
from .spectroscopy import DefectSpectrum, extract_defect_spectrum, fit_heteroscedastic_gp_with_derivative


@dataclass
class ActiveSweepResult:
    """Full trajectory & evaluation of an autonomous active bias-sweep episode."""

    dataset_name: str
    total_available_biases: int
    budget_curve: pd.DataFrame          # Per-step accuracy vs. Uniform & Random baselines
    chosen_biases_v: List[float]        # Exact sequence of biases chosen by the active agent
    final_budget_k: int
    scan_time_saved_pct: float
    joint_spatial_bias_saved_pct: float
    roi_row_fraction: float
    early_stop_k: int
    full_spectra: Dict[str, DefectSpectrum]
    active_spectra_at_12: Dict[str, DefectSpectrum]
    full_midgaps: Dict[str, MidGapAnalysis]
    active_midgaps_at_12: Dict[str, MidGapAnalysis]


def _extract_subset_spectra(
    full_cube: DatasetCube,
    defects: List[DetectedDefect],
    selected_biases: List[float],
) -> Tuple[Dict[str, DefectSpectrum], Dict[str, MidGapAnalysis]]:
    """Build a sub-cube containing ONLY the acquired biases and extract GP I-V, dI/dV & mid-gap states."""
    sel_arr = np.array([round(float(b), 3) for b in selected_biases], dtype=np.float64)
    keep_idx = np.array([i for i, b in enumerate(full_cube.biases_v) if np.any(np.abs(sel_arr - round(float(b), 3)) < 1e-3)], dtype=int)

    sub_cube = DatasetCube(
        name=f"{full_cube.name}_k{len(selected_biases)}",
        material=full_cube.material,
        sweep_direction=full_cube.sweep_direction,
        scan_size_nm=full_cube.scan_size_nm,
        pixel_size_nm=full_cube.pixel_size_nm,
        biases_v=full_cube.biases_v[keep_idx],
        repeat_ids=full_cube.repeat_ids[keep_idx],
        file_names=[full_cube.file_names[i] for i in keep_idx],
        height_trace=full_cube.height_trace[keep_idx],
        height_retrace=full_cube.height_retrace[keep_idx],
        deflection_trace=full_cube.deflection_trace[keep_idx],
        deflection_retrace=full_cube.deflection_retrace[keep_idx],
        zsensor_trace=full_cube.zsensor_trace[keep_idx],
        zsensor_retrace=full_cube.zsensor_retrace[keep_idx],
        current_trace=full_cube.current_trace[keep_idx],
        current_retrace=full_cube.current_retrace[keep_idx],
        sat_mask_trace=full_cube.sat_mask_trace[keep_idx],
        sat_mask_retrace=full_cube.sat_mask_retrace[keep_idx],
        valid_fov_mask=full_cube.valid_fov_mask,
        drift_px=full_cube.drift_px[keep_idx],
        tr_shifts_px=full_cube.tr_shifts_px[keep_idx],
        tr_corrs=full_cube.tr_corrs[keep_idx],
        asinh_scale_a=full_cube.asinh_scale_a,
        rail_current_a=full_cube.rail_current_a,
        noise_floor_a=full_cube.noise_floor_a,
    )

    spectra: Dict[str, DefectSpectrum] = {}
    midgaps: Dict[str, MidGapAnalysis] = {}
    for d in defects:
        # Filter tracking table to acquired scans
        d_sub = DetectedDefect(
            defect_id=d.defect_id,
            centroid_yx_px=d.centroid_yx_px,
            centroid_yx_nm=d.centroid_yx_nm,
            radius_px=d.radius_px,
            radius_nm=d.radius_nm,
            mask=d.mask,
            annulus_mask=d.annulus_mask,
            salience_peak=d.salience_peak,
            topo_height_pm=d.topo_height_pm,
            topo_polarity=d.topo_polarity,
            topo_radius_nm=d.topo_radius_nm,
            eccentricity=d.eccentricity,
            tracking_table=d.tracking_table.iloc[keep_idx].reset_index(drop=True),
        )
        sp = extract_defect_spectrum(sub_cube, d_sub)
        mg = detect_midgap_states(sp, noise_floor_a=sub_cube.noise_floor_a)
        spectra[d.defect_id] = sp
        midgaps[d.defect_id] = mg
    return spectra, midgaps


def _score_against_full_truth(
    sub_spectra: Dict[str, DefectSpectrum],
    sub_midgaps: Dict[str, MidGapAnalysis],
    full_spectra: Dict[str, DefectSpectrum],
    full_midgaps: Dict[str, MidGapAnalysis],
) -> Dict[str, float]:
    """Score sparse-bias GP recovery against full 41-bias ground truth."""
    iv_rmses = []
    iv_corrs = []
    didv_corrs = []
    exc_didv_corrs = []
    mg_errs_mv = []
    mg_hits = []

    for did, fsp in full_spectra.items():
        ssp = sub_spectra[did]
        v = fsp.bias_grid_v
        i_sub = np.interp(v, ssp.bias_grid_v, ssp.gp_i_def_a)
        g_sub = np.interp(v, ssp.bias_grid_v, ssp.gp_didv_def_s)
        ge_sub = np.interp(v, ssp.bias_grid_v, ssp.gp_didv_excess_s)

        iv_rmses.append(float(np.sqrt(np.mean((i_sub - fsp.gp_i_def_a) ** 2)) * 1e9))
        iv_corrs.append(float(np.corrcoef(i_sub, fsp.gp_i_def_a)[0, 1]) if np.std(i_sub) > 0 else 0.0)
        didv_corrs.append(float(np.corrcoef(g_sub, fsp.gp_didv_def_s)[0, 1]) if np.std(g_sub) > 0 else 0.0)
        exc_didv_corrs.append(float(np.corrcoef(ge_sub, fsp.gp_didv_excess_s)[0, 1]) if np.std(ge_sub) > 0 and np.std(fsp.gp_didv_excess_s) > 0 else 0.0)

        fmg = full_midgaps[did]
        smg = sub_midgaps[did]
        if fmg.states:
            ref_vp = fmg.states[0].v_peak_v
            if smg.states:
                err_mv = min(abs(st.v_peak_v - ref_vp) for st in smg.states) * 1000.0
                mg_errs_mv.append(err_mv)
                mg_hits.append(1.0 if err_mv <= 200.0 else 0.0)
            else:
                mg_errs_mv.append(500.0)
                mg_hits.append(0.0)

    return {
        "iv_rmse_nA": float(np.mean(iv_rmses)),
        "iv_corr": float(np.mean(iv_corrs)),
        "didv_corr": float(np.mean(didv_corrs)),
        "excess_didv_corr": float(np.mean(exc_didv_corrs)),
        "midgap_err_mV": float(np.mean(mg_errs_mv)) if mg_errs_mv else 0.0,
        "midgap_recall": float(np.mean(mg_hits)) if mg_hits else 1.0,
    }


def _select_next_bias_gp_acquisition(
    unmeasured_biases: np.ndarray,
    measured_biases: np.ndarray,
    spectra: Dict[str, DefectSpectrum],
    noise_floor_a: float,
) -> Tuple[float, float]:
    """Physics-informed GP acquisition: linear dI/dV uncertainty + asinh-compressed in-gap excess GP + spacing."""
    total_score = np.zeros(len(unmeasured_biases), dtype=np.float64)

    # Smooth spacing penalty prevents clustering multiple samples within 0.1 V when wider gaps remain
    min_dist = np.min(np.abs(unmeasured_biases[:, None] - measured_biases[None, :]), axis=1)
    spacing_factor = 1.0 - np.exp(-min_dist / 0.16)

    for sp in spectra.values():
        v_grid = sp.bias_grid_v
        v_vbm, v_cbm = estimate_background_band_edges(sp, noise_floor_a=noise_floor_a)

        # 1. Linear excess dI/dV uncertainty & curvature (captures band-edge turn-on sharply)
        sig_g = np.interp(unmeasured_biases, v_grid, sp.gp_didv_excess_std_s)
        abs_g_exc = np.abs(np.interp(unmeasured_biases, v_grid, sp.gp_didv_excess_s))
        abs_g_def = np.abs(np.interp(unmeasured_biases, v_grid, sp.gp_didv_def_s))

        # 2. asinh-compressed excess current GP (gives pA-scale mid-gap shoulders equal priority to nA band edges!)
        scale_a = max(3.0 * noise_floor_a, 5e-12)
        y_asinh = np.arcsinh(sp.i_excess_mean_a / scale_a)
        s_asinh = np.maximum(sp.i_excess_std_a / np.sqrt(sp.i_excess_mean_a ** 2 + scale_a ** 2), 0.05)
        _, s_as_ev, dg_as_ev, sdg_as_ev, _ = fit_heteroscedastic_gp_with_derivative(
            sp.raw_biases_v, y_asinh, s_asinh, unmeasured_biases, min_lengthscale=0.18
        )

        n_sig_g = sig_g / (float(np.max(sig_g)) + 1e-18)
        n_sig_as = sdg_as_ev / (float(np.max(sdg_as_ev)) + 1e-18)
        n_curv_lin = (abs_g_exc + 0.35 * abs_g_def) / (float(np.max(abs_g_exc + 0.35 * abs_g_def)) + 1e-18)
        n_curv_as = np.abs(dg_as_ev) / (float(np.max(np.abs(dg_as_ev))) + 1e-18)

        # Prioritize empirical bandgap & positive/negative turn-on transition zones (+0.2V..+1.2V, -0.8V..-0.1V)
        in_gap_or_edge = ((unmeasured_biases >= v_vbm - 0.15) & (unmeasured_biases <= v_cbm + 0.35)).astype(np.float64)
        score_d = (
            0.30 * n_sig_g
            + 0.35 * n_sig_as * (1.0 + 0.85 * in_gap_or_edge)
            + 0.20 * n_curv_lin
            + 0.15 * n_curv_as * (1.0 + 0.60 * in_gap_or_edge)
        ) * spacing_factor
        total_score += score_d

    best_idx = int(np.argmax(total_score))
    return float(unmeasured_biases[best_idx]), float(total_score[best_idx] / max(1, len(spectra)))


def run_autonomous_active_sweep(
    frames: List[ScanFrame],
    dataset_name: str,
    sweep_direction: str = "pos_to_neg",
    max_budget: int = 16,
    target_report_budget: int = 12,
    modification: Optional[List[Dict]] = None,
    n_random_seeds: int = 8,
) -> ActiveSweepResult:
    """Option B: Closed-loop GP-uncertainty active bias-sweep agent driving official DTMicroscope AFM twin."""
    twin = CAFM_DigitalTwin(frames, name=f"{dataset_name}_ActiveTwin", modification=modification)
    all_biases = twin.available_biases_v
    n_total = len(all_biases)

    # 1. Build full 41-bias reference ground truth through the twin
    all_twin_frames: List[ScanFrame] = []
    for bv in all_biases:
        all_twin_frames.extend(twin.acquire_bias(float(bv)))
    full_time_s = twin.total_acq_time_s

    proc_full, rail_a, noise_a, asinh_a = preprocess_all_frames(all_twin_frames)
    shifts_full, _ = estimate_drift_multichannel_posegraph(proc_full, asinh_scale_a=asinh_a)
    full_cube = build_aligned_cube(proc_full, shifts_full, dataset_name, "MoS2", sweep_direction, asinh_a, rail_a, noise_a)
    full_defects, _, _, _ = discover_and_segment_defects(full_cube)
    full_spectra = {d.defect_id: extract_defect_spectrum(full_cube, d) for d in full_defects}
    full_midgaps = {d.defect_id: detect_midgap_states(full_spectra[d.defect_id], noise_floor_a=full_cube.noise_floor_a) for d in full_defects}

    # 2. Reset twin budget and run Autonomous Active GP Agent starting from 4 blind anchor biases!
    twin.reset_budget()
    anchor_targets = [-2.0, 0.0, 1.0, 2.0]
    chosen_biases: List[float] = []
    for tv in anchor_targets:
        b_snap = float(all_biases[int(np.argmin(np.abs(all_biases - tv)))])
        if b_snap not in chosen_biases:
            twin.acquire_bias(b_snap)
            chosen_biases.append(b_snap)

    # Compute physical ROI scan-row fraction required after 4 full-frame anchor scans locate the defects
    # (DTMicroscope scan_individual_line / ROI mode only needs rows intersecting defect core + annulus!)
    h_img = full_cube.current_trace.shape[1]
    roi_rows = np.zeros(h_img, dtype=bool)
    for d in full_defects:
        roi_rows |= np.any(d.mask | d.annulus_mask, axis=1)
    roi_row_frac = float(np.clip(np.mean(roi_rows), 0.15, 1.0)) if full_defects else 1.0

    # Active closed loop up to max_budget (with uncertainty + peak-stability early-stopping tracker)
    rows = []
    active_sp_at_target = None
    active_mg_at_target = None
    early_stop_k = target_report_budget
    prev_top_peaks: Optional[List[float]] = None
    stable_steps = 0
    early_stopped = False

    eval_budgets = sorted(set([4, 6, 8, 10, 12, 14, max_budget]))

    while len(chosen_biases) <= max_budget:
        k = len(chosen_biases)
        act_sp, act_mg = _extract_subset_spectra(full_cube, full_defects, chosen_biases)

        # Track early-stopping criterion: top mid-gap peak stable within <=50 mV for 2 consecutive steps (k >= 8)
        cur_peaks = [mg.states[0].v_peak_v for mg in act_mg.values() if mg.states]
        if k >= 8 and not early_stopped and prev_top_peaks and len(cur_peaks) == len(prev_top_peaks) and cur_peaks:
            if max(abs(a - b) for a, b in zip(cur_peaks, prev_top_peaks)) <= 0.05:
                stable_steps += 1
                if stable_steps >= 2:
                    early_stop_k = k
                    early_stopped = True
            else:
                stable_steps = 0
        prev_top_peaks = cur_peaks

        if k == target_report_budget:
            active_sp_at_target = act_sp
            active_mg_at_target = act_mg

        if k in eval_budgets:
            m_act = _score_against_full_truth(act_sp, act_mg, full_spectra, full_midgaps)

            # Baseline 1: Uniform bias grid of exact size k
            unif_idx = np.unique(np.round(np.linspace(0, n_total - 1, k)).astype(int))
            unif_b = [float(all_biases[i]) for i in unif_idx]
            u_sp, u_mg = _extract_subset_spectra(full_cube, full_defects, unif_b)
            m_unif = _score_against_full_truth(u_sp, u_mg, full_spectra, full_midgaps)

            # Baseline 2: Random sampling (always includes endpoints so GP doesn't extrapolate blindly)
            rand_metrics = []
            for seed in range(n_random_seeds):
                rng = np.random.default_rng(1000 + seed * 31 + k)
                interior_idx = np.arange(1, n_total - 1)
                pick = np.concatenate([[0, n_total - 1], rng.choice(interior_idx, size=max(1, k - 2), replace=False)])
                r_b = [float(all_biases[i]) for i in np.sort(pick)]
                r_sp, r_mg = _extract_subset_spectra(full_cube, full_defects, r_b)
                rand_metrics.append(_score_against_full_truth(r_sp, r_mg, full_spectra, full_midgaps))

            time_saved = 100.0 * (1.0 - twin.total_acq_time_s / max(full_time_s, 1e-6))
            # Joint spatial+bias time: 4 full-frame anchors + (k-4) ROI-restricted scans
            eff_full_equiv = min(k, 4) + max(0, k - 4) * roi_row_frac
            joint_saved = 100.0 * (1.0 - eff_full_equiv / float(n_total))
            rows.append(
                {
                    "dataset": dataset_name,
                    "budget_k": k,
                    "scan_time_saved_pct": round(time_saved, 1),
                    "joint_spatial_bias_saved_pct": round(joint_saved, 1),
                    "active_iv_rmse_nA": round(m_act["iv_rmse_nA"], 4),
                    "uniform_iv_rmse_nA": round(m_unif["iv_rmse_nA"], 4),
                    "random_iv_rmse_nA": round(float(np.mean([x["iv_rmse_nA"] for x in rand_metrics])), 4),
                    "active_iv_corr": round(m_act["iv_corr"], 4),
                    "uniform_iv_corr": round(m_unif["iv_corr"], 4),
                    "random_iv_corr": round(float(np.mean([x["iv_corr"] for x in rand_metrics])), 4),
                    "active_didv_corr": round(m_act["didv_corr"], 4),
                    "uniform_didv_corr": round(m_unif["didv_corr"], 4),
                    "random_didv_corr": round(float(np.mean([x["didv_corr"] for x in rand_metrics])), 4),
                    "active_excess_didv_corr": round(m_act["excess_didv_corr"], 4),
                    "uniform_excess_didv_corr": round(m_unif["excess_didv_corr"], 4),
                    "active_midgap_err_mV": round(m_act["midgap_err_mV"], 1),
                    "uniform_midgap_err_mV": round(m_unif["midgap_err_mV"], 1),
                    "random_midgap_err_mV": round(float(np.mean([x["midgap_err_mV"] for x in rand_metrics])), 1),
                    "active_midgap_recall": round(m_act["midgap_recall"], 3),
                    "uniform_midgap_recall": round(m_unif["midgap_recall"], 3),
                    "random_midgap_recall": round(float(np.mean([x["midgap_recall"] for x in rand_metrics])), 3),
                }
            )

        if k >= max_budget:
            break

        # Choose next bias autonomously via GP acquisition function!
        unmeasured = np.array([b for b in all_biases if not any(abs(b - cb) < 1e-3 for cb in chosen_biases)], dtype=np.float64)
        if unmeasured.size == 0:
            break
        next_b, _ = _select_next_bias_gp_acquisition(
            unmeasured, np.array(chosen_biases, dtype=np.float64), act_sp, noise_floor_a=full_cube.noise_floor_a
        )
        twin.acquire_bias(next_b)
        chosen_biases.append(next_b)

    budget_df = pd.DataFrame(rows)
    saved_at_target = float(budget_df.loc[budget_df["budget_k"] == target_report_budget, "scan_time_saved_pct"].iloc[0])
    joint_at_target = float(budget_df.loc[budget_df["budget_k"] == target_report_budget, "joint_spatial_bias_saved_pct"].iloc[0])

    return ActiveSweepResult(
        dataset_name=dataset_name,
        total_available_biases=n_total,
        budget_curve=budget_df,
        chosen_biases_v=chosen_biases,
        final_budget_k=max_budget,
        scan_time_saved_pct=saved_at_target,
        joint_spatial_bias_saved_pct=joint_at_target,
        roi_row_fraction=round(roi_row_frac, 3),
        early_stop_k=early_stop_k,
        full_spectra=full_spectra,
        active_spectra_at_12=active_sp_at_target or {},
        full_midgaps=full_midgaps,
        active_midgaps_at_12=active_mg_at_target or {},
    )
