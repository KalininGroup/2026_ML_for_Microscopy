"""Cycle 5: Material-agnostic background band-edge estimation & statistical mid-gap state detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import find_peaks

from .spectroscopy import DefectSpectrum


@dataclass
class MidGapState:
    """Detected candidate mid-gap electronic state inside the empirical background gap."""

    v_peak_v: float
    v_start_v: float
    v_end_v: float
    fwhm_v: float
    rel_gap_position: float       # 0 = VBM, 1 = CBM
    excess_didv_ns: float         # Excess dI/dV in nS
    z_score: float
    feenstra_prominence: float
    confidence_tier: str          # TIER_1_REVERSIBLE_MIDGAP / TIER_2_HYSTERETIC_TRAPPING / TIER_3_BAND_EDGE_PERTURBATION
    state_type: str = "conductive_resonance"  # 'conductive_resonance' | 'sub_nA_ingap_feature'


@dataclass
class MidGapAnalysis:
    """Complete empirical bandgap and mid-gap state report for a defect."""

    defect_id: str
    v_vbm_v: float
    v_cbm_v: float
    apparent_gap_v: float
    z_excess_grid: np.ndarray
    excess_didv_s: np.ndarray
    states: List[MidGapState] = field(default_factory=list)
    summary_text: str = ""


def estimate_background_band_edges(spec: DefectSpectrum, noise_floor_a: float) -> Tuple[float, float]:
    """Self-calibrated estimation of apparent VBM and CBM from pristine background I-V & dI/dV.

    Requires zero hardcoded material bandgaps; adapts to n-type, p-type, or wide-gap materials.
    """
    v = spec.bias_grid_v
    i_bg = np.abs(spec.gp_i_bg_a)
    g_bg = np.abs(spec.gp_didv_bg_s)
    g_std = spec.gp_didv_bg_std_s

    # Determine quiet near-zero baseline noise floor from |V| <= 0.35 V
    near_zero = np.abs(v) <= 0.35
    if np.any(near_zero):
        i_zero_ref = float(np.percentile(i_bg[near_zero], 90))
        g_zero_ref = float(np.percentile(g_bg[near_zero], 90))
    else:
        i_zero_ref = noise_floor_a
        g_zero_ref = noise_floor_a

    # Dynamic turn-on threshold: must exceed both noise floor and 4% of high-bias background scale
    valid_neg = (v < -0.15) & spec.valid_grid_mask
    valid_pos = (v > 0.15) & spec.valid_grid_mask

    max_i_neg = float(np.max(i_bg[valid_neg])) if np.any(valid_neg) else noise_floor_a
    max_i_pos = float(np.max(i_bg[valid_pos])) if np.any(valid_pos) else noise_floor_a

    i_thresh_neg = max(5.0 * noise_floor_a, 3.0 * i_zero_ref, 0.05 * max_i_neg)
    i_thresh_pos = max(5.0 * noise_floor_a, 3.0 * i_zero_ref, 0.05 * max_i_pos)
    g_thresh = max(3.5 * g_zero_ref, 3.0 * float(np.median(g_std)))

    # Walk outward from 0 V toward negative bias to find sustained VBM turn-on
    v_vbm = float(v.min()) * 0.75
    neg_idx = np.where(v < -0.15)[0][::-1]  # from -0.15 toward -2.0
    consec = 0
    for idx in neg_idx:
        if i_bg[idx] > i_thresh_neg and g_bg[idx] > g_thresh:
            consec += 1
            if consec >= 4:
                v_vbm = float(v[idx + 3])
                break
        else:
            consec = 0

    # Walk outward from 0 V toward positive bias to find sustained CBM turn-on
    v_cbm = float(v.max()) * 0.75
    pos_idx = np.where(v > 0.15)[0]  # from +0.15 toward +2.0
    consec = 0
    for idx in pos_idx:
        if i_bg[idx] > i_thresh_pos and g_bg[idx] > g_thresh:
            consec += 1
            if consec >= 4:
                v_cbm = float(v[idx - 3])
                break
        else:
            consec = 0

    # Ensure sensible physical ordering
    if v_cbm - v_vbm < 0.4:
        v_vbm = max(float(v.min()) * 0.7, -0.8)
        v_cbm = min(float(v.max()) * 0.7, 0.8)

    return float(v_vbm), float(v_cbm)


def detect_midgap_states(
    spec: DefectSpectrum,
    noise_floor_a: float,
    z_threshold: float = 2.5,
    opposite_sweep_spec: Optional[DefectSpectrum] = None,
) -> MidGapAnalysis:
    """Detect bias windows & peaks corresponding to localized mid-gap electronic states."""
    v = spec.bias_grid_v
    v_vbm, v_cbm = estimate_background_band_edges(spec, noise_floor_a=noise_floor_a)
    gap_width = max(v_cbm - v_vbm, 1e-6)

    # Row-matched excess differential conductance and calibrated statistical z-score
    excess_g = spec.gp_didv_excess_s
    comb_g_std = spec.gp_didv_excess_std_s + 1e-13
    z_excess = excess_g / comb_g_std

    # Also compute empirical raw excess-current z-score (catches pA-scale in-gap peaks even when high bias is 7 nA!)
    raw_v = spec.raw_biases_v
    raw_z_i = np.abs(spec.i_excess_mean_a) / np.maximum(spec.i_excess_std_a, 1e-13)
    raw_z_interp = np.interp(v, raw_v, raw_z_i)

    # Restrict search window to empirical bandgap (+ small 0.15 V margin to detect shallow band-edge states)
    in_search = (v >= v_vbm - 0.15) & (v <= v_cbm + 0.15) & spec.valid_grid_mask

    # Peak detection on positive excess conductance z-score
    z_search = np.where(in_search, np.maximum(z_excess, 0.0), 0.0)
    dv = float(v[1] - v[0])
    min_dist_pts = max(3, int(round(0.18 / dv)))
    peaks, _ = find_peaks(z_search, height=z_threshold, prominence=max(0.8, 0.25 * z_threshold), distance=min_dist_pts)

    # Also inspect opposite sweep peaks if available for cross-sweep Tier 1 confirmation
    opp_peaks_v: List[float] = []
    if opposite_sweep_spec is not None:
        opp_exc = opposite_sweep_spec.gp_didv_excess_s
        opp_std = opposite_sweep_spec.gp_didv_excess_std_s + 1e-13
        opp_z = np.where(opposite_sweep_spec.valid_grid_mask, np.maximum(opp_exc / opp_std, 0.0), 0.0)
        opp_idx, _ = find_peaks(opp_z, height=z_threshold * 0.85, distance=min_dist_pts)
        opp_peaks_v = [float(opposite_sweep_spec.bias_grid_v[p]) for p in opp_idx]
        # Include sub-nA raw excess peaks from opposite sweep too
        opp_raw_z = np.abs(opposite_sweep_spec.i_excess_mean_a) / np.maximum(opposite_sweep_spec.i_excess_std_a, 1e-13)
        opp_r_idx, _ = find_peaks(opp_raw_z, height=3.5, prominence=1.5)
        opp_peaks_v.extend([float(opposite_sweep_spec.raw_biases_v[p]) for p in opp_r_idx])

    states: List[MidGapState] = []
    for p_idx in peaks:
        vp = float(v[p_idx])
        zp = float(z_search[p_idx])
        gp = float(excess_g[p_idx])

        half_level = max(1.5, 0.5 * zp)
        left = p_idx
        while left > 0 and z_search[left - 1] >= half_level:
            left -= 1
        right = p_idx
        while right < len(v) - 1 and z_search[right + 1] >= half_level:
            right += 1

        v_start = float(v[left])
        v_end = float(v[right])
        fwhm = max(v_end - v_start, dv * 2.0)
        rel_pos = float((vp - v_vbm) / gap_width)
        feen_exc = float(spec.feenstra_def[p_idx] - spec.feenstra_bg[p_idx])

        near_edge = (vp < v_vbm + 0.12) or (vp > v_cbm - 0.12)
        if near_edge:
            tier = "TIER_3_BAND_EDGE_PERTURBATION"
        elif opp_peaks_v:
            if any(abs(vp - op) <= 0.28 for op in opp_peaks_v):
                tier = "TIER_1_REVERSIBLE_MIDGAP"
            else:
                tier = "TIER_2_HYSTERETIC_TRAPPING"
        else:
            tier = "TIER_1_REVERSIBLE_MIDGAP" if zp >= 4.0 else "TIER_2_HYSTERETIC_TRAPPING"

        states.append(
            MidGapState(
                v_peak_v=round(vp, 3),
                v_start_v=round(v_start, 3),
                v_end_v=round(v_end, 3),
                fwhm_v=round(fwhm, 3),
                rel_gap_position=round(rel_pos, 3),
                excess_didv_ns=round(gp * 1e9, 4),
                z_score=round(zp, 2),
                feenstra_prominence=round(feen_exc, 3),
                confidence_tier=tier,
                state_type="conductive_resonance",
            )
        )

    # Secondary sub-nA localized in-gap feature scan strictly inside the empirical gap
    # (Catches pA-scale resonances when forward band-edge current is >100x larger than gap current!)
    strict_gap_raw = (raw_v > v_vbm + 0.15) & (raw_v < v_cbm - 0.15) & (spec.sat_fraction < 0.15)
    raw_z_gap = np.where(strict_gap_raw, raw_z_i, 0.0)
    r_peaks, _ = find_peaks(raw_z_gap, height=4.0, prominence=2.0, distance=2)
    for rp in r_peaks:
        vp = float(raw_v[rp])
        if any(abs(vp - st.v_peak_v) <= 0.25 for st in states):
            continue
        zp = float(raw_z_gap[rp])
        left = rp
        while left > 0 and raw_z_gap[left - 1] >= max(2.0, 0.4 * zp):
            left -= 1
        right = rp
        while right < len(raw_v) - 1 and raw_z_gap[right + 1] >= max(2.0, 0.4 * zp):
            right += 1
        v_start = float(raw_v[left])
        v_end = float(raw_v[right])
        fwhm = max(v_end - v_start, 0.1)
        rel_pos = float((vp - v_vbm) / gap_width)
        near_grid = int(np.argmin(np.abs(v - vp)))
        gp = float(excess_g[near_grid])
        feen_exc = float(spec.feenstra_def[near_grid] - spec.feenstra_bg[near_grid])
        if opp_peaks_v and any(abs(vp - op) <= 0.28 for op in opp_peaks_v):
            tier = "TIER_1_REVERSIBLE_MIDGAP"
        else:
            tier = "TIER_2_HYSTERETIC_TRAPPING"
        states.append(
            MidGapState(
                v_peak_v=round(vp, 3),
                v_start_v=round(v_start, 3),
                v_end_v=round(v_end, 3),
                fwhm_v=round(fwhm, 3),
                rel_gap_position=round(rel_pos, 3),
                excess_didv_ns=round(gp * 1e9, 4),
                z_score=round(zp, 2),
                feenstra_prominence=round(feen_exc, 3),
                confidence_tier=tier,
                state_type="sub_nA_ingap_feature",
            )
        )

    # Sort by statistical strength
    states.sort(key=lambda s: s.z_score, reverse=True)

    if states:
        desc = "; ".join(
            f"{s.v_peak_v:+.2f} V ([{s.v_start_v:+.2f}, {s.v_end_v:+.2f}] V, Z={s.z_score:.1f}, {s.confidence_tier})"
            for s in states
        )
        summary = f"Empirical gap [{v_vbm:+.2f}, {v_cbm:+.2f}] V ({gap_width:.2f} V). Mid-gap states: {desc}."
    else:
        summary = f"Empirical gap [{v_vbm:+.2f}, {v_cbm:+.2f}] V ({gap_width:.2f} V). No statistically significant mid-gap resonance (Z>{z_threshold:.1f}) detected."

    return MidGapAnalysis(
        defect_id=spec.defect_id,
        v_vbm_v=round(v_vbm, 3),
        v_cbm_v=round(v_cbm, 3),
        apparent_gap_v=round(gap_width, 3),
        z_excess_grid=z_excess,
        excess_didv_s=excess_g,
        states=states,
        summary_text=summary,
    )
