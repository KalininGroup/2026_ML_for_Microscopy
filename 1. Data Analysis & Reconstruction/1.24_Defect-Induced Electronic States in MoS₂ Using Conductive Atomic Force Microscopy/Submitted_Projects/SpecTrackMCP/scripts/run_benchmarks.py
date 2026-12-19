"""Cycle 8: Synthetic Ground-Truth Recovery, Ablation Study & WSe2 Transferability Benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_pipeline import match_opposite_sweeps_and_finalize, process_single_dataset
from spectrotrack.synthetic_bench import generate_synthetic_cafm_benchmark


def evaluate_material_benchmark(material: str, out_dir: Path, attempt_live_mcp: bool = False) -> dict:
    """Run full SpectroTrack-MCP pipeline on synthetic ground truth and score every cycle."""
    bench = generate_synthetic_cafm_benchmark(material=material, img_size=128, seed=42 if material == "MoS2" else 77)
    fwd_name = f"{material}_Fwd"
    rev_name = f"{material}_Rev"

    res_fwd = process_single_dataset(
        bench.frames_fwd,
        name=fwd_name,
        material=material,
        sweep_direction="pos_to_neg",
        out_dir=out_dir,
        run_ablation=True,
        true_drift=bench.true_drift_fwd_px,
    )
    res_rev = process_single_dataset(
        bench.frames_rev,
        name=rev_name,
        material=material,
        sweep_direction="neg_to_pos",
        out_dir=out_dir,
        run_ablation=True,
        true_drift=bench.true_drift_rev_px,
    )

    final = match_opposite_sweeps_and_finalize(
        {fwd_name: res_fwd, rev_name: res_rev},
        sweep_pairs=[(fwd_name, rev_name)],
        out_dir=out_dir,
        material=material,
        attempt_live_mcp=attempt_live_mcp,
    )

    # 1. Cycle 2 Drift RMSE (Multi-Channel PoseGraph vs Current-Only Ablation)
    est_fwd = res_fwd["cube"].drift_px
    true_fwd = bench.true_drift_fwd_px
    # Align constant zero-offset (median centered)
    diff_mc = (est_fwd - np.median(est_fwd, axis=0)) - (true_fwd - np.median(true_fwd, axis=0))
    rmse_mc_px = float(np.sqrt(np.mean(np.sum(diff_mc ** 2, axis=1))))

    curr_only = res_fwd["current_only_drift"]
    diff_co = (curr_only - np.median(curr_only, axis=0)) - (true_fwd - np.median(true_fwd, axis=0))
    rmse_co_px = float(np.sqrt(np.mean(np.sum(diff_co ** 2, axis=1))))

    # 2. Trace-Retrace shift error
    tr_est = np.median(res_fwd["cube"].tr_shifts_px, axis=0)
    tr_err_px = float(np.hypot(tr_est[0] - bench.true_tr_shift_px[0], tr_est[1] - bench.true_tr_shift_px[1]))

    # 3. Cycle 3 Blind Defect Detection Precision / Recall / Centroid Error (Forward sweep)
    det_defects = res_fwd["defects"]
    matched_gt = set()
    centroid_errs_px = []
    midgap_peak_errs_mv = []
    for d in det_defects:
        dists = [np.hypot(d.centroid_yx_px[0] - gt.cy_px, d.centroid_yx_px[1] - gt.cx_px) for gt in bench.defects_gt]
        best_i = int(np.argmin(dists))
        if dists[best_i] <= 8.0 and best_i not in matched_gt:
            matched_gt.add(best_i)
            centroid_errs_px.append(float(dists[best_i]))
            gt_obj = bench.defects_gt[best_i]
            mg = res_fwd["midgaps"][d.defect_id]
            if gt_obj.midgap_peaks and mg.states:
                true_vp = gt_obj.midgap_peaks[0][0]
                best_mg_err = min(abs(st.v_peak_v - true_vp) for st in mg.states)
                midgap_peak_errs_mv.append(float(best_mg_err * 1000.0))

    tp = len(matched_gt)
    fp = len(det_defects) - tp
    fn = len(bench.defects_gt) - tp
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    # 4. Cycle 5 Band-Edge Error
    any_mg = next(iter(res_fwd["midgaps"].values())) if res_fwd["midgaps"] else None
    vbm_err_v = abs(any_mg.v_vbm_v - bench.true_v_vbm) if any_mg else np.nan
    cbm_err_v = abs(any_mg.v_cbm_v - bench.true_v_cbm) if any_mg else np.nan

    metrics = {
        "material": material,
        "scan_size_nm": bench.scan_size_nm,
        "drift_rmse_multichannel_px": round(rmse_mc_px, 4),
        "drift_rmse_current_only_px": round(rmse_co_px, 4),
        "drift_improvement_factor": round(rmse_co_px / max(rmse_mc_px, 1e-6), 2),
        "tr_shift_error_px": round(tr_err_px, 4),
        "defects_planted": len(bench.defects_gt),
        "defects_detected": len(det_defects),
        "detection_precision": round(precision, 4),
        "detection_recall": round(recall, 4),
        "detection_f1": round(f1, 4),
        "mean_centroid_error_px": round(float(np.mean(centroid_errs_px)), 3) if centroid_errs_px else None,
        "mean_midgap_peak_error_mV": round(float(np.mean(midgap_peak_errs_mv)), 1) if midgap_peak_errs_mv else None,
        "vbm_error_v": round(float(vbm_err_v), 3),
        "cbm_error_v": round(float(cbm_err_v), 3),
        "valency_mcp_status": final["summary"]["valency_mcp_status"],
    }
    (out_dir / f"benchmark_metrics_{material}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    bench_root = ROOT / "outputs" / "benchmarks"
    print("=== Running Cycle 8 Synthetic Ground-Truth Benchmark: MoS2 (n-type, 85 nm) ===")
    m_mos2 = evaluate_material_benchmark("MoS2", bench_root / "MoS2", attempt_live_mcp=False)
    print(json.dumps(m_mos2, indent=2))

    print("\n=== Running Cycle 8 Transferability Benchmark: WSe2 (p-type, 20 nm) ===")
    m_wse2 = evaluate_material_benchmark("WSe2", bench_root / "WSe2", attempt_live_mcp=False)
    print(json.dumps(m_wse2, indent=2))


if __name__ == "__main__":
    main()
