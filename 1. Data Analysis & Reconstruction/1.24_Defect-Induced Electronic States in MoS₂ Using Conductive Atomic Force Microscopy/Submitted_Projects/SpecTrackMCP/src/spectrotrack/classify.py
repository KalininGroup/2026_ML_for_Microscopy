"""Cycle 6: Multimodal defect feature engineering (topography + I-V/dI/dV) & unsupervised classification."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .detect_track import DetectedDefect
from .midgap import MidGapAnalysis
from .spectroscopy import DefectSpectrum


FEATURE_COLUMNS = [
    "topo_height_pm",
    "topo_abs_height_pm",
    "topo_radius_nm",
    "eccentricity",
    "salience_peak",
    "onset_pos_shift_v",
    "onset_neg_shift_v",
    "rectification_log10",
    "zero_bias_conductance_ns",
    "peak_excess_didv_ns",
    "contrast_polarity",
    "n_midgap_states",
    "primary_midgap_v",
    "primary_midgap_rel_pos",
    "primary_midgap_fwhm_v",
    "r_elec_median_nm",
    "r_elec_to_topo_ratio",
    "hysteresis_index",
]


def extract_multimodal_features(
    dataset_name: str,
    defect: DetectedDefect,
    spec: DefectSpectrum,
    midgap: MidGapAnalysis,
    hysteresis_info: Optional[Dict[str, float]] = None,
) -> Dict:
    """Extract 18 physics-interpretable multimodal features combining topography & spectroscopy."""
    v = spec.bias_grid_v
    valid = spec.valid_grid_mask

    # Reference positive and negative bias currents for rectification ratio
    pos_mask = valid & (v >= max(0.5, midgap.v_cbm_v * 0.7))
    neg_mask = valid & (v <= min(-0.5, midgap.v_vbm_v * 0.7))
    i_pos = float(np.median(np.abs(spec.gp_i_def_a[pos_mask]))) if np.any(pos_mask) else 1e-13
    i_neg = float(np.median(np.abs(spec.gp_i_def_a[neg_mask]))) if np.any(neg_mask) else 1e-13
    rect_log10 = float(np.log10((i_pos + 1e-13) / (i_neg + 1e-13)))

    # Zero-bias conductance
    zero_idx = int(np.argmin(np.abs(v)))
    g_zero_ns = float(spec.gp_didv_def_s[zero_idx] * 1e9)

    # Defect onset voltages relative to background band edges
    exc_i = np.abs(spec.gp_i_def_a) - np.abs(spec.gp_i_bg_a)
    peak_exc_didv_ns = float(np.max(midgap.excess_didv_s[valid]) * 1e9) if np.any(valid) else 0.0
    contrast_polarity = float(np.sign(np.median(exc_i[valid]))) if np.any(valid) else 0.0

    # Shift of defect turn-on relative to background VBM / CBM
    def_thresh = max(float(np.percentile(np.abs(spec.gp_i_def_a[valid]), 20)) * 3.0, 1e-12)
    pos_on = v[(v > 0.1) & valid & (np.abs(spec.gp_i_def_a) > def_thresh)]
    neg_on = v[(v < -0.1) & valid & (np.abs(spec.gp_i_def_a) > def_thresh)]
    v_on_pos = float(pos_on[0]) if pos_on.size > 0 else midgap.v_cbm_v
    v_on_neg = float(neg_on[-1]) if neg_on.size > 0 else midgap.v_vbm_v
    onset_pos_shift = v_on_pos - midgap.v_cbm_v
    onset_neg_shift = v_on_neg - midgap.v_vbm_v

    # Primary mid-gap state descriptors
    if midgap.states:
        top_st = midgap.states[0]
        mg_v = top_st.v_peak_v
        mg_rel = top_st.rel_gap_position
        mg_fwhm = top_st.fwhm_v
    else:
        mg_v = 0.0
        mg_rel = 0.5
        mg_fwhm = 0.0

    # Bias-dependent electronic spatial halo radius
    r_elec_vals = defect.tracking_table["r_elec_nm"].dropna().values
    r_elec_med = float(np.median(r_elec_vals)) if r_elec_vals.size > 0 else defect.radius_nm
    r_ratio = r_elec_med / max(defect.topo_radius_nm, 0.1)

    hyst_idx = float(hysteresis_info.get("hysteresis_index", 0.0)) if hysteresis_info else 0.0

    # Heuristic physical phenotype label using interior mid-gap states (excluding band-edge perturbations)
    interior_states = [s for s in midgap.states if s.confidence_tier != "TIER_3_BAND_EDGE_PERTURBATION"]
    if contrast_polarity < 0 and len(interior_states) == 0:
        phenotype = "insulating_or_scattering_defect"
    elif len(interior_states) > 0:
        if any(s.v_peak_v > 0.05 for s in interior_states) and any(s.v_peak_v < -0.05 for s in interior_states):
            phenotype = "amphoteric_multistate_midgap_defect"
        elif interior_states[0].v_peak_v >= 0.0:
            phenotype = "unoccupied_midgap_acceptor_like_defect"
        else:
            phenotype = "occupied_midgap_donor_like_defect"
    else:
        phenotype = "band_edge_or_barrier_lowering_defect"

    return {
        "uid": f"{dataset_name}:{defect.defect_id}",
        "dataset": dataset_name,
        "defect_id": defect.defect_id,
        "centroid_y_nm": round(defect.centroid_yx_nm[0], 3),
        "centroid_x_nm": round(defect.centroid_yx_nm[1], 3),
        "topo_polarity": defect.topo_polarity,
        "phenotype_prelim": phenotype,
        "v_vbm_v": midgap.v_vbm_v,
        "v_cbm_v": midgap.v_cbm_v,
        "topo_height_pm": round(defect.topo_height_pm, 2),
        "topo_abs_height_pm": round(abs(defect.topo_height_pm), 2),
        "topo_radius_nm": round(defect.topo_radius_nm, 3),
        "eccentricity": round(defect.eccentricity, 3),
        "salience_peak": round(defect.salience_peak, 2),
        "onset_pos_shift_v": round(onset_pos_shift, 3),
        "onset_neg_shift_v": round(onset_neg_shift, 3),
        "rectification_log10": round(rect_log10, 3),
        "zero_bias_conductance_ns": round(g_zero_ns, 4),
        "peak_excess_didv_ns": round(peak_exc_didv_ns, 4),
        "contrast_polarity": round(contrast_polarity, 2),
        "n_midgap_states": len(midgap.states),
        "primary_midgap_v": round(mg_v, 3),
        "primary_midgap_rel_pos": round(mg_rel, 3),
        "primary_midgap_fwhm_v": round(mg_fwhm, 3),
        "r_elec_median_nm": round(r_elec_med, 3),
        "r_elec_to_topo_ratio": round(r_ratio, 3),
        "hysteresis_index": round(hyst_idx, 3),
        "midgap_summary": midgap.summary_text,
    }


# Sweep-invariant physical subset used for clustering so opposite sweeps (DS1↔DS2) group identical defects!
SWEEP_INVARIANT_COLUMNS = [
    "topo_abs_height_pm",
    "topo_radius_nm",
    "eccentricity",
    "contrast_polarity",
    "n_midgap_states",
    "primary_midgap_rel_pos",
    "primary_midgap_fwhm_v",
    "r_elec_median_nm",
    "r_elec_to_topo_ratio",
    "hysteresis_index",
]


def classify_defects_multimodal(
    feature_rows: List[Dict],
    spectra_map: Dict[str, DefectSpectrum],
    distance_threshold: float = 0.85,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Perform sweep-invariant unsupervised multimodal clustering combining morphology + relative-gap dI/dV."""
    df = pd.DataFrame(feature_rows)
    n = len(df)
    if n == 0:
        return df, np.zeros((0, 0))
    if n == 1:
        df["cluster_id"] = 1
        df["pca_1"] = 0.0
        df["pca_2"] = 0.0
        return df, np.ones((1, 1))

    # 1. Standardized sweep-invariant multimodal feature distance
    X_raw = df[SWEEP_INVARIANT_COLUMNS].fillna(0.0).values.astype(np.float64)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)
    d_feat = np.linalg.norm(X_std[:, None, :] - X_std[None, :, :], axis=2) / np.sqrt(X_std.shape[1])

    # 2. Band-edge-normalized excess dI/dV spectral shape on relative gap coordinate u = (V - V_VBM)/(V_CBM - V_VBM)
    #    Removes sweep-hysteresis voltage shift so forward (+2->-2V) & reverse (-2->+2V) match identically!
    common_u = np.linspace(-0.25, 1.45, 121)
    spec_vecs = []
    for _, row in df.iterrows():
        uid = row["uid"]
        sp = spectra_map[uid]
        v_vbm = float(row.get("v_vbm_v", -1.2))
        v_cbm = float(row.get("v_cbm_v", 1.0))
        gap = max(v_cbm - v_vbm, 0.4)
        u_grid = (sp.bias_grid_v - v_vbm) / gap
        exc = np.interp(common_u, u_grid, sp.gp_didv_excess_s)
        norm = np.linalg.norm(exc) + 1e-18
        spec_vecs.append(exc / norm)
    S = np.asarray(spec_vecs)
    cos_sim = np.clip(S @ S.T, -1.0, 1.0)
    d_spec = 1.0 - cos_sim

    # 3. Fused multimodal distance & similarity matrix
    d_fused = 0.65 * d_feat + 0.35 * d_spec
    np.fill_diagonal(d_fused, 0.0)
    d_fused = 0.5 * (d_fused + d_fused.T)
    sim_matrix = np.exp(-d_fused)

    # Hierarchical clustering
    condensed = squareform(d_fused, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=distance_threshold, criterion="distance")
    df["cluster_id"] = labels

    # 2D PCA projection for visualization
    n_comp = min(2, n, X_std.shape[1])
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(X_std)
    df["pca_1"] = coords[:, 0]
    df["pca_2"] = coords[:, 1] if n_comp >= 2 else 0.0

    return df, sim_matrix
