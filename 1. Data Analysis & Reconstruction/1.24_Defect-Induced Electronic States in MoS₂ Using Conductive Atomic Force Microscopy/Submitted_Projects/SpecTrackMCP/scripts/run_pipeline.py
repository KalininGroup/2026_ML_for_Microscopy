"""End-to-end reproducible CLI for SpectroTrack-MCP (Cycles 1–7) on Asylum Research .ibw datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack import DatasetCube, ScanFrame
from spectrotrack.classify import classify_defects_multimodal, extract_multimodal_features
from spectrotrack.detect_track import DetectedDefect, discover_and_segment_defects
from spectrotrack.drift import (
    align_sweep_pair,
    build_aligned_cube,
    estimate_drift_current_only,
    estimate_drift_multichannel_posegraph,
)
from spectrotrack.io_ibw import load_ibw_dataset
from spectrotrack.midgap import MidGapAnalysis, detect_midgap_states
from spectrotrack.preprocess import preprocess_all_frames
from spectrotrack.spectroscopy import DefectSpectrum, compute_sweep_hysteresis, extract_defect_spectrum
from spectrotrack.valency_agent import run_valency_attribution_cycle
from spectrotrack.visualize import (
    plot_defect_discovery_and_flags,
    plot_defect_spectroscopy_and_midgap,
    plot_drift_diagnostics,
    plot_multimodal_classification,
)


def process_single_dataset(
    frames: List[ScanFrame],
    name: str,
    material: str,
    sweep_direction: str,
    out_dir: Path,
    run_ablation: bool = True,
    true_drift: Optional[np.ndarray] = None,
) -> Dict:
    """Execute Cycles 1–5 on one dataset sweep and save diagnostics + plots."""
    ds_out = out_dir / name
    ds_out.mkdir(parents=True, exist_ok=True)

    # Cycle 1B: Preprocessing, saturation masking, Trace↔Retrace subpixel alignment
    proc_frames, rail_a, noise_floor_a, asinh_scale_a = preprocess_all_frames(frames)

    # Cycle 2: Multi-channel pose-graph spatial drift correction
    shifts_px, drift_diag = estimate_drift_multichannel_posegraph(proc_frames, asinh_scale_a=asinh_scale_a)
    curr_only_drift = estimate_drift_current_only(proc_frames, asinh_scale_a=asinh_scale_a) if run_ablation else None

    cube = build_aligned_cube(
        proc_frames,
        shifts_px=shifts_px,
        name=name,
        material=material,
        sweep_direction=sweep_direction,
        asinh_scale_a=asinh_scale_a,
        rail_current_a=rail_a,
        noise_floor_a=noise_floor_a,
    )
    pd.DataFrame(cube.qa_records).to_csv(ds_out / "qa_summary.csv", index=False)

    # Cycle 3: Blind multi-bias defect discovery & reliability-flagged tracking
    defects, salience, topo_z, _ = discover_and_segment_defects(cube)

    # Cycle 4 & 5: Uncertainty-aware GP spectroscopy & self-calibrated mid-gap detection
    spectra: Dict[str, DefectSpectrum] = {}
    midgaps: Dict[str, MidGapAnalysis] = {}
    for d in defects:
        d.tracking_table.to_csv(ds_out / f"{d.defect_id}_tracking_flags.csv", index=False)
        spec = extract_defect_spectrum(cube, d)
        mg = detect_midgap_states(spec, noise_floor_a=cube.noise_floor_a)
        spectra[d.defect_id] = spec
        midgaps[d.defect_id] = mg

        # Export tabular spectrum
        pd.DataFrame(
            {
                "bias_v": spec.raw_biases_v,
                "i_def_mean_nA": spec.i_def_mean_a * 1e9,
                "i_def_std_nA": spec.i_def_std_a * 1e9,
                "i_bg_mean_nA": spec.i_bg_mean_a * 1e9,
                "i_excess_mean_nA": spec.i_excess_mean_a * 1e9,
                "sat_fraction": spec.sat_fraction,
                "reliability_flag": spec.reliability_flags,
                "savgol_didv_nS": spec.savgol_didv_def_s * 1e9,
            }
        ).to_csv(ds_out / f"{d.defect_id}_iv_raw.csv", index=False)

        pd.DataFrame(
            {
                "bias_v": spec.bias_grid_v,
                "gp_i_def_nA": spec.gp_i_def_a * 1e9,
                "gp_i_def_std_nA": spec.gp_i_def_std_a * 1e9,
                "gp_didv_def_nS": spec.gp_didv_def_s * 1e9,
                "gp_didv_def_std_nS": spec.gp_didv_def_std_s * 1e9,
                "gp_didv_bg_nS": spec.gp_didv_bg_s * 1e9,
                "feenstra_def": spec.feenstra_def,
                "z_excess": mg.z_excess_grid,
            }
        ).to_csv(ds_out / f"{d.defect_id}_gp_spectroscopy.csv", index=False)

    # Figures 1–2
    plot_drift_diagnostics(cube, ds_out / "fig1_drift_alignment.png", current_only_drift=curr_only_drift, true_drift=true_drift)
    plot_defect_discovery_and_flags(cube, salience, defects, ds_out / "fig2_defect_discovery_tracking.png")

    return {
        "name": name,
        "cube": cube,
        "salience": salience,
        "drift_diag": drift_diag,
        "current_only_drift": curr_only_drift,
        "defects": defects,
        "spectra": spectra,
        "midgaps": midgaps,
    }


def match_opposite_sweeps_and_finalize(
    results: Dict[str, Dict],
    sweep_pairs: List[Tuple[str, str]],
    out_dir: Path,
    material: str = "MoS2",
    attempt_live_mcp: bool = True,
    cached_audit_path: Optional[Path] = None,
) -> Dict:
    """Cross-register opposite sweeps (e.g. DS1↔DS2, DS3↔DS4), compute hysteresis, classify & run Valency MCP."""
    hysteresis_map: Dict[str, Dict[str, float]] = {}
    opp_spec_map: Dict[str, DefectSpectrum] = {}

    for fwd_name, rev_name in sweep_pairs:
        if fwd_name not in results or rev_name not in results:
            continue
        res_f, res_r = results[fwd_name], results[rev_name]
        shift_px, psr = align_sweep_pair(
            res_f["cube"],
            res_r["cube"],
            salience_ref=res_f.get("salience"),
            salience_mov=res_r.get("salience"),
        )

        for df in res_f["defects"]:
            best_dr = None
            best_dist = np.inf
            for dr in res_r["defects"]:
                # Map rev defect centroid into fwd frame
                ry_mapped = dr.centroid_yx_px[0] + shift_px[0]
                rx_mapped = dr.centroid_yx_px[1] + shift_px[1]
                dist = float(np.hypot(df.centroid_yx_px[0] - ry_mapped, df.centroid_yx_px[1] - rx_mapped))
                if dist < best_dist:
                    best_dist = dist
                    best_dr = dr

            if best_dr is not None and best_dist <= max(df.radius_px * 2.5, 16.0):
                sp_f = res_f["spectra"][df.defect_id]
                sp_r = res_r["spectra"][best_dr.defect_id]
                hyst = compute_sweep_hysteresis(sp_f, sp_r)
                hyst["matched_partner"] = f"{rev_name}:{best_dr.defect_id}"
                hyst["cross_sweep_offset_px"] = round(best_dist, 2)
                hyst["cross_sweep_psr"] = round(psr, 2)

                uid_f = f"{fwd_name}:{df.defect_id}"
                uid_r = f"{rev_name}:{best_dr.defect_id}"
                hysteresis_map[uid_f] = hyst
                hysteresis_map[uid_r] = {**hyst, "matched_partner": uid_f}
                opp_spec_map[uid_f] = sp_r
                opp_spec_map[uid_r] = sp_f

                # Re-run Cycle 5 with opposite sweep for Tier 1 reversible confirmation!
                res_f["midgaps"][df.defect_id] = detect_midgap_states(
                    sp_f, noise_floor_a=res_f["cube"].noise_floor_a, opposite_sweep_spec=sp_r
                )
                res_r["midgaps"][best_dr.defect_id] = detect_midgap_states(
                    sp_r, noise_floor_a=res_r["cube"].noise_floor_a, opposite_sweep_spec=sp_f
                )

    # Emit Figure 3 per defect (now with opposite-sweep overlay!) & gather Cycle 6 features
    feature_rows = []
    all_spectra: Dict[str, DefectSpectrum] = {}

    for ds_name, res in results.items():
        ds_out = out_dir / ds_name
        for d in res["defects"]:
            uid = f"{ds_name}:{d.defect_id}"
            sp = res["spectra"][d.defect_id]
            mg = res["midgaps"][d.defect_id]
            all_spectra[uid] = sp
            plot_defect_spectroscopy_and_midgap(
                ds_name, sp, mg, ds_out / f"fig3_{d.defect_id}_spectroscopy_midgap.png", opp_spec=opp_spec_map.get(uid)
            )
            feature_rows.append(
                extract_multimodal_features(ds_name, d, sp, mg, hysteresis_info=hysteresis_map.get(uid))
            )

    # Cycle 6: Multimodal Classification
    classified_df, sim_matrix = classify_defects_multimodal(feature_rows, all_spectra)
    classified_df.to_csv(out_dir / "multimodal_defect_catalog.csv", index=False)
    plot_multimodal_classification(classified_df, sim_matrix, out_dir / "fig4_multimodal_classification.png")

    # Cycle 7: Valency MCP Literature-Grounded Attribution
    cards, audit_trail = run_valency_attribution_cycle(
        classified_df,
        output_dir=out_dir / "valency_mcp",
        material=material,
        attempt_live_mcp=attempt_live_mcp,
        cached_audit_path=cached_audit_path,
    )

    summary = {
        "material": material,
        "datasets_processed": list(results.keys()),
        "total_defects_discovered": int(len(classified_df)),
        "hysteresis_pairs": hysteresis_map,
        "valency_mcp_status": audit_trail.get("connection_status"),
    }
    (out_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "classified_df": classified_df,
        "sim_matrix": sim_matrix,
        "cards": cards,
        "audit_trail": audit_trail,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description="Run SpectroTrack-MCP end-to-end on Asylum Research .ibw folders.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root folder containing Dataset 1..4 (or single .ibw folder)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "real_run")
    parser.add_argument("--material", type=str, default="MoS2")
    parser.add_argument("--offline-mcp", action="store_true", help="Skip live Valency MCP HTTP call (still writes query manifest)")
    parser.add_argument("--cached-mcp", type=Path, default=None, help="Optional cached valency_audit_trail.json")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Discover Dataset 1..4 subfolders or single folder
    subfolders = sorted([p for p in args.data_root.iterdir() if p.is_dir() and ((p / "IBW").is_dir() or list(p.glob("*.ibw")))])
    if not subfolders:
        subfolders = [args.data_root]

    sweep_defaults = {
        "Dataset 1": "pos_to_neg",
        "Dataset 2": "neg_to_pos",
        "Dataset 3": "pos_to_neg",
        "Dataset 4": "neg_to_pos",
    }

    results = {}
    for folder in subfolders:
        ds_name = folder.name
        frames, sweep_dir = load_ibw_dataset(folder, sweep_direction=sweep_defaults.get(ds_name))
        print(f"[SpectroTrack] Loaded {ds_name}: {len(frames)} scans ({frames[0].scan_size_nm:.1f} nm, {sweep_dir})")
        results[ds_name] = process_single_dataset(
            frames, name=ds_name, material=args.material, sweep_direction=sweep_dir, out_dir=args.out_dir
        )

    pairs = [("Dataset 1", "Dataset 2"), ("Dataset 3", "Dataset 4")]
    final = match_opposite_sweeps_and_finalize(
        results,
        sweep_pairs=pairs,
        out_dir=args.out_dir,
        material=args.material,
        attempt_live_mcp=not args.offline_mcp,
        cached_audit_path=args.cached_mcp,
    )
    print(f"[SpectroTrack] Done! Discovered {len(final['classified_df'])} defect tracks across {len(results)} datasets.")
    print(f"[SpectroTrack] Valency MCP status: {final['summary']['valency_mcp_status']}")


if __name__ == "__main__":
    main()
