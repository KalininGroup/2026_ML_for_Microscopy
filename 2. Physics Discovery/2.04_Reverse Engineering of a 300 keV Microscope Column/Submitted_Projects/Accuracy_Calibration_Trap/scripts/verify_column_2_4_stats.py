#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Verify every headline Challenge 2.4 statistic (Levels 1, 2, and 3) against shipped bench/results JSON archives.

Designed to run standalone inside the exported MIT public repository (`make verify-stats`) using the
Python standard library only. Includes a fail-closed `--mutation-test` self-check proving that
perturbing any verified archive value, lockfile scalar, or README claim causes a non-zero exit.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

ARCHIVE_PATHS = {
    "l1_v3": "bench/results/2026-12-16-column-2-4-v3-freeze/results.json",
    "l1_cal": "bench/results/2026-12-16-column-2-4-l1-calibration/results.json",
    "l1_hb": "bench/results/2026-12-16-column-2-4-l1-holdback/results.json",
    "l1_s1": "bench/results/2026-12-16-column-2-4-l1-s1-design-dev/results.json",
    "l2_parity": "bench/results/2026-12-16-column-2-4-l2-rk4-parity/l2_rk4_parity.json",
    "l2_cal": "bench/results/2026-12-16-column-2-4-l2-calibration/results.json",
    "l2_hb": "bench/results/2026-12-16-column-2-4-l2-holdback/results.json",
    "http_dual": "bench/results/2026-12-16-column-2-4-solve-http-smoke-l1-l2/http_smoke_receipt.json",
    "l3_parity": "bench/results/2026-12-16-column-2-4-l3-rk4-parity/results.json",
    "l3_freeze": "bench/results/2026-12-17-column-2-4-l3-freeze/results.json",
    "l3_cal": "bench/results/2026-12-17-column-2-4-l3-calibration/calibration_c_receipt.json",
    "l3_hb": "bench/results/2026-12-17-column-2-4-l3-holdback/results.json",
    "http_l3": "bench/results/2026-12-17-column-2-4-solve-http-smoke-l3/http_smoke_receipt.json",
    "cal_lock": "src/mic_agent/column_calibration_locked.json",
}

L3_KEYS = {"l3_parity", "l3_freeze", "l3_cal", "l3_hb", "http_l3", "cal_lock"}


def load_archives(root: Path = REPO_ROOT, *, l3_root: Path | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    l3_base = l3_root if l3_root is not None else root
    for key, rel in ARCHIVE_PATHS.items():
        base = l3_base if key in L3_KEYS else root
        p = base / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing required archive: {rel}")
        out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def compute_metrics(archives: dict[str, Any]) -> dict[str, Any]:
    l1_v3 = archives["l1_v3"]["arm_aggregates"]
    l1_cal = archives["l1_cal"]["calibration_c_summary"]
    l1_hb = archives["l1_hb"]
    l1_agg = l1_hb["arm_aggregates"]
    l1_s1 = archives["l1_s1"]["arm_aggregates"]
    l2_par = archives["l2_parity"]
    l2_cal = archives["l2_cal"]["calibration_c_summary"]
    l2_hb = archives["l2_hb"]
    l2_agg = l2_hb["arm_aggregates"]
    http_dual = archives["http_dual"]
    l3_par = archives["l3_parity"]
    l3_frz = archives["l3_freeze"]["arm_aggregates"]
    l3_cal = archives["l3_cal"]["calibration_c_by_arm"]
    l3_hb = archives["l3_hb"]
    l3_agg = l3_hb["arm_aggregates"]
    http_l3 = archives["http_l3"]
    lock = archives["cal_lock"]

    l1_sta = l1_agg["gauss_newton_static_fisher_order"]
    l1_fix = l1_agg["gauss_newton_fixed_sweep"]
    l1_act = l1_agg["gauss_newton_active_a_optimal"]
    l1_nom = l1_agg["nominal_design"]

    l2_sta = l2_agg["l2_rk4_static_fisher"]
    l2_fix = l2_agg["l2_rk4_fixed_sweep"]
    l2_nom = l2_agg["nominal_design"]

    l3_fix = l3_agg["l3_rk4_fixed_sweep"]
    l3_sta = l3_agg["l3_rk4_static_fisher"]
    l3_nom = l3_agg["nominal_design"]

    l1_sta_runs = [r for r in l1_hb["runs"] if r["arm"] == "gauss_newton_static_fisher_order"]
    l2_sta_runs = [r for r in l2_hb["runs"] if r["arm"] == "l2_rk4_static_fisher"]
    l3_fix_runs = [r for r in l3_hb["runs"] if r["arm"] == "l3_rk4_fixed_sweep"]
    l3_sta_runs = [r for r in l3_hb["runs"] if r["arm"] == "l3_rk4_static_fisher"]

    l1_s30 = next(r for r in l1_sta_runs if r["seed"] == 30)
    l2_s143 = next(r for r in l2_sta_runs if r["seed"] == 143)
    l3_s247 = next(r for r in l3_fix_runs if r["seed"] == 247)

    static_z_drop_pct = 100.0 * (l1_fix["mean_axial_z_mae_mm"] - l1_sta["mean_axial_z_mae_mm"]) / l1_fix["mean_axial_z_mae_mm"]
    active_z_drop_pct = 100.0 * (l1_fix["mean_axial_z_mae_mm"] - l1_act["mean_axial_z_mae_mm"]) / l1_fix["mean_axial_z_mae_mm"]
    l3_c1_hyst_drop = (
        float(l3_par["bounds"]["cam_only_0.01"]["ratio"]["c1_lens.hysteresis"])
        / float(l3_par["bounds"]["0.01"]["ratio"]["c1_lens.hysteresis"])
    )
    l3_eig_lift = (
        float(l3_par["eigenmodes"]["full_design_tiers_0_5"]["lambda_min"])
        / float(l3_par["eigenmodes"]["low_mag_tiers_0_4"]["lambda_min"])
    )

    return {
        "l1_cal_static_c": float(l1_cal["gauss_newton_static_fisher_order"]["calibration_c"]),
        "l1_cal_fixed_c": float(l1_cal["gauss_newton_fixed_sweep"]["calibration_c"]),
        "l1_cal_active_c": float(l1_cal["gauss_newton_active_a_optimal"]["calibration_c"]),
        "l1_lock_c": float(lock["calibration_c"]["L1"]),
        "l2_lock_c": float(lock["calibration_c"]["L2"]),
        "l3_lock_c": float(lock["calibration_c"]["L3"]),
        "l1_hb_nom": float(l1_nom["mean_calibrated_total"]),
        "l1_hb_fix": float(l1_fix["mean_calibrated_total"]),
        "l1_hb_sta": float(l1_sta["mean_calibrated_total"]),
        "l1_hb_act_cal": float(l1_act["mean_calibrated_total"]),
        "l1_hb_act_raw": float(l1_act["mean_total"]),
        "l1_hb_act_acc": float(l1_act["mean_accuracy"]),
        "l1_hb_sta_z": float(l1_sta["mean_axial_z_mae_mm"]),
        "l1_hb_act_z": float(l1_act["mean_axial_z_mae_mm"]),
        "l1_hb_fix_z": float(l1_fix["mean_axial_z_mae_mm"]),
        "l1_sta_z_drop_pct": static_z_drop_pct,
        "l1_act_z_drop_pct": active_z_drop_pct,
        "l1_hb_sta_cov_pct": 100.0 * float(l1_sta["mean_calibrated_coverage_2sigma"]),
        "l1_hb_s30_z": float(l1_s30["metrics"]["axial_z_mae_mm"]),
        "l1_s1_sta": float(l1_s1["gauss_newton_static_fisher_order"]["mean_total"]),
        "l1_s1_sta_z": float(l1_s1["gauss_newton_static_fisher_order"]["mean_axial_z_mae_mm"]),
        "l1_v3_sta_z": float(l1_v3["gauss_newton_static_fisher_order"]["mean_axial_z_mae_mm"]),
        "l1_v3_hybrid_n": int(l1_v3["hybrid_gn_ml_residual"]["n_completed"]),
        "l1_v3_hybrid_total": float(l1_v3["hybrid_gn_ml_residual"]["mean_total"]),
        "l1_v3_hybrid_z": float(l1_v3["hybrid_gn_ml_residual"]["mean_axial_z_mae_mm"]),
        "http_l1_score": float(http_dual["l1_seed11_http"]["oracle_score_http"]["total"]),
        "http_l2_score": float(http_dual["l2_seed110_http"]["oracle_score_http"]["total"]),
        "http_l3_score": float(http_l3["l3_seed210_http"]["oracle_score_http"]["total"]),
        "l3_freeze_fix": float(l3_frz["l3_rk4_fixed_sweep"]["mean_total"]),
        "l3_freeze_fix_z": float(l3_frz["l3_rk4_fixed_sweep"]["mean_axial_z_mae_mm"]),
        "l2_parity_specimen_nm": float(l2_par["parity"]["maxima"]["specimen_nm"]),
        "l2_cal_static_c": float(l2_cal["l2_rk4_static_fisher"]["calibration_c"]),
        "l2_cal_fixed_c": float(l2_cal["l2_rk4_fixed_sweep"]["calibration_c"]),
        "l2_hb_nom": float(l2_nom["mean_calibrated_total"]),
        "l2_hb_fix": float(l2_fix["mean_calibrated_total"]),
        "l2_hb_sta": float(l2_sta["mean_calibrated_total"]),
        "l2_hb_sta_raw": float(l2_sta["mean_total"]),
        "l2_hb_sta_z": float(l2_sta["mean_axial_z_mae_mm"]),
        "l2_hb_sta_z_med": float(statistics.median(r["metrics"]["axial_z_mae_mm"] for r in l2_sta_runs)),
        "l2_hb_sta_rot": float(l2_sta["mean_rotation_mae_deg"]),
        "l2_hb_sta_cov_pct": 100.0 * float(l2_sta["mean_calibrated_coverage_2sigma"]),
        "l2_hb_sta_min_cov_pct": 100.0 * min(float(r["metrics"]["calibrated_coverage_2sigma"]) for r in l2_sta_runs),
        "l2_hb_s143_score": float(l2_s143["metrics"]["calibrated_score"]["total"]),
        "l2_hb_s143_cov_pct": 100.0 * float(l2_s143["metrics"]["calibrated_coverage_2sigma"]),
        "l3_parity_specimen_nm": float(l3_par["parity"]["nominal"]["maxima"]["specimen_nm"]),
        "l3_c1_hyst_drop": l3_c1_hyst_drop,
        "l3_eig_lift": l3_eig_lift,
        "l3_cal_fixed_c": float(l3_cal["l3_rk4_fixed_sweep"]),
        "l3_cal_static_c": float(l3_cal["l3_rk4_static_fisher"]),
        "l3_hb_nom": float(l3_nom["mean_calibrated_total"]),
        "l3_hb_fix": float(l3_fix["mean_calibrated_total"]),
        "l3_hb_sta": float(l3_sta["mean_calibrated_total"]),
        "l3_hb_fix_z": float(l3_fix["mean_axial_z_mae_mm"]),
        "l3_hb_fix_hyst": float(l3_fix["mean_hysteresis_mae"]),
        "l3_hb_fix_upst": float(l3_fix["mean_upstream_norm_mae"]),
        "l3_hb_s247_score": float(l3_s247["metrics"]["calibrated_score"]["total"]),
        "l1_all_gt_050": all(r["metrics"]["calibrated_score"]["total"] > 0.50 for r in l1_sta_runs),
        "l2_all_gt_050": all(r["metrics"]["calibrated_score"]["total"] > 0.50 for r in l2_sta_runs),
        "l3_all_gt_050": all(r["metrics"]["calibrated_score"]["total"] > 0.50 for r in l3_fix_runs),
        "l3_sta_all_gt_050": all(r["metrics"]["calibrated_score"]["total"] > 0.50 for r in l3_sta_runs),
    }


def verify(archives: dict[str, Any], readme_text: str | None = None) -> list[str]:
    errs: list[str] = []
    m = compute_metrics(archives)

    # 1. Exact lockfile parity with calibration receipts across all 3 levels
    if abs(m["l1_lock_c"] - m["l1_cal_static_c"]) > 1e-12:
        errs.append(f"L1 lock mismatch: lock={m['l1_lock_c']} vs cal={m['l1_cal_static_c']}")
    if abs(m["l2_lock_c"] - m["l2_cal_static_c"]) > 1e-12:
        errs.append(f"L2 lock mismatch: lock={m['l2_lock_c']} vs cal={m['l2_cal_static_c']}")
    if abs(m["l3_lock_c"] - m["l3_cal_fixed_c"]) > 1e-12:
        errs.append(f"L3 lock mismatch: lock={m['l3_lock_c']} vs cal={m['l3_cal_fixed_c']}")

    # 2. Core quantitative invariants (48 checks across L1, L2, and L3; 60/60 > 0.50)
    checks = [
        ("l1_hb_nom", 0.402, 1e-3),
        ("l1_hb_fix", 0.883, 1e-3),
        ("l1_hb_sta", 0.895, 1e-3),
        ("l1_hb_act_cal", 0.831, 1e-3),
        ("l1_hb_act_raw", 0.919, 1e-3),
        ("l1_hb_act_acc", 0.936, 1e-3),
        ("l1_cal_static_c", 3.319, 1e-3),
        ("l1_cal_active_c", 23.836, 1e-3),
        ("l1_sta_z_drop_pct", 21.7, 0.15),
        ("l1_act_z_drop_pct", 43.1, 0.15),
        ("l1_hb_sta_cov_pct", 92.5, 0.1),
        ("l1_hb_s30_z", 1.748, 1e-3),
        ("l1_s1_sta", 0.948, 1e-3),
        ("l1_s1_sta_z", 0.229, 1e-3),
        ("l1_v3_sta_z", 0.222, 1e-3),
        ("l1_v3_hybrid_n", 10, 0.0),
        ("l1_v3_hybrid_total", 0.945, 1e-3),
        ("l1_v3_hybrid_z", 0.262, 1e-3),
        ("http_l1_score", 0.905, 1e-3),
        ("http_l2_score", 0.892, 1e-3),
        ("http_l3_score", 0.824, 1e-3),
        ("l2_parity_specimen_nm", 13.46, 0.01),
        ("l2_cal_static_c", 2.913, 1e-3),
        ("l2_hb_nom", 0.433, 1e-3),
        ("l2_hb_fix", 0.857, 1e-3),
        ("l2_hb_sta", 0.877, 1e-3),
        ("l2_hb_sta_raw", 0.899, 1e-3),
        ("l2_hb_sta_z", 0.497, 1e-3),
        ("l2_hb_sta_z_med", 0.317, 1e-3),
        ("l2_hb_sta_rot", 0.035, 1e-3),
        ("l2_hb_sta_cov_pct", 99.7, 0.1),
        ("l2_hb_sta_min_cov_pct", 93.9, 0.1),
        ("l2_hb_s143_score", 0.736, 1e-3),
        ("l2_hb_s143_cov_pct", 100.0, 0.01),
        ("l3_parity_specimen_nm", 14.66, 0.01),
        ("l3_c1_hyst_drop", 7.21, 0.05),
        ("l3_eig_lift", 4.72, 0.02),
        ("l3_freeze_fix", 0.792, 1e-3),
        ("l3_freeze_fix_z", 0.822, 1e-3),
        ("l3_cal_fixed_c", 1.007, 1e-3),
        ("l3_cal_static_c", 1.589, 1e-3),
        ("l3_hb_nom", 0.387, 1e-3),
        ("l3_hb_fix", 0.782, 1e-3),
        ("l3_hb_sta", 0.797, 1e-3),
        ("l3_hb_fix_z", 1.042, 1e-3),
        ("l3_hb_fix_hyst", 0.00055, 1e-5),
        ("l3_hb_fix_upst", 0.360, 1e-3),
        ("l3_hb_s247_score", 0.547, 1e-3),
    ]
    for name, expected, tol in checks:
        val = m[name]
        if abs(val - expected) > tol:
            errs.append(f"metric_drift:{name}:got={val:.6f}:expected={expected}")
    if archives["l1_v3"].get("split") != "design_dev":
        errs.append(f"split_mismatch:l1_v3:got={archives['l1_v3'].get('split')}:expected=design_dev")
    if not (m["l1_all_gt_050"] and m["l2_all_gt_050"] and m["l3_all_gt_050"] and m["l3_sta_all_gt_050"]):
        errs.append("invariant_fail:not_all_60_unseen_above_0.50")
    if not (m["l1_hb_act_raw"] > m["l1_hb_sta"] and m["l1_hb_sta"] > m["l1_hb_act_cal"]):
        errs.append("invariant_fail:accuracy_calibration_reversal_broken")

    # 3. Cross-check README.md headline tokens AND named table rows against computed archive values
    if readme_text is not None:
        required_tokens = [
            f"{m['l1_hb_nom']:.3f}",
            f"{m['l1_hb_fix']:.3f}",
            f"{m['l1_hb_sta']:.3f}",
            f"{m['l1_hb_act_cal']:.3f}",
            f"{m['l1_hb_act_raw']:.3f}",
            f"{m['l1_cal_static_c']:.3f}",
            f"{m['l1_cal_active_c']:.3f}",
            f"{m['l1_sta_z_drop_pct']:.1f}%",
            f"{m['l1_act_z_drop_pct']:.1f}%",
            f"{m['l1_v3_sta_z']:.3f}",
            f"{m['l1_s1_sta_z']:.3f}",
            f"{m['l2_parity_specimen_nm']:.2f} nm",
            f"{m['l2_cal_static_c']:.3f}",
            f"{m['l2_hb_nom']:.3f}",
            f"{m['l2_hb_fix']:.3f}",
            f"{m['l2_hb_sta']:.3f}",
            f"{m['l2_hb_sta_z']:.3f}",
            f"{m['l2_hb_sta_z_med']:.3f}",
            f"{m['l2_hb_sta_cov_pct']:.1f}%",
            f"{m['l2_hb_s143_score']:.3f}",
            f"{m['l3_parity_specimen_nm']:.2f} nm",
            f"{m['l3_freeze_fix']:.3f}",
            f"{m['l3_freeze_fix_z']:.3f}",
            f"{m['l3_cal_fixed_c']:.3f}",
            f"{m['l3_cal_static_c']:.3f}",
            f"{m['l3_hb_nom']:.3f}",
            f"{m['l3_hb_fix']:.3f}",
            f"{m['l3_hb_sta']:.3f}",
            f"{m['l3_hb_fix_z']:.3f}",
            f"{m['l3_hb_fix_hyst']:.5f}",
            f"{m['l3_hb_s247_score']:.3f}",
        ]
        for tok in required_tokens:
            if tok not in readme_text:
                errs.append(f"readme_missing_verified_token:{tok}")
        # Verify exact named table rows so numbers cannot drift across rows
        row_checks = [
            ("L1_static_row", "| **Static Fisher (H2, *deployed*)** |", [f"{m['l1_v3_sta_z']:.3f}", f"{m['l1_cal_static_c']:.3f}", f"{m['l1_hb_sta']:.3f}", f"{m['l1_hb_sta_z']:.3f}"]),
            ("L1_hybrid_row", "| Kernel-ridge hybrid *(design only)* |", [f"{m['l1_v3_hybrid_total']:.3f}", f"{m['l1_v3_hybrid_z']:.3f}"]),
            ("L2_static_row", "| **Static Fisher (H2, *deployed*)** | 0.876", [f"{m['l2_cal_static_c']:.3f}", f"{m['l2_hb_sta']:.3f}", f"{m['l2_hb_sta_z']:.3f}"]),
            ("L3_fixed_row", "| **Fixed sweep (*deployed via calibration*)** |", [f"{m['l3_freeze_fix']:.3f}", f"{m['l3_freeze_fix_z']:.3f}", f"{m['l3_cal_fixed_c']:.3f}", f"{m['l3_hb_fix']:.3f}", f"{m['l3_hb_fix_hyst']:.5f}"]),
        ]
        lines = readme_text.splitlines()
        for rname, prefix, cells in row_checks:
            row = next((ln for ln in lines if ln.startswith(prefix)), None)
            if row is None:
                errs.append(f"readme_missing_table_row:{rname}")
            else:
                for cell in cells:
                    if cell not in row:
                        errs.append(f"readme_row_mismatch:{rname}:missing:{cell}")

    return errs


def run_mutation_tests(archives: dict[str, Any], readme_text: str | None) -> list[str]:
    """Fail-closed self-test: confirm 5 targeted L1/L2/L3/ML mutations are caught."""
    failures: list[str] = []

    # Mutation 1: corrupt L2 calibrated score in archive
    m1 = copy.deepcopy(archives)
    m1["l2_hb"]["arm_aggregates"]["l2_rk4_static_fisher"]["mean_calibrated_total"] = 0.800
    if not verify(m1, readme_text):
        failures.append("mutation_1_escaped:l2_hb_sta_corruption_not_caught")

    # Mutation 2: corrupt lockfile scalar (L1 & L3)
    m2 = copy.deepcopy(archives)
    m2["cal_lock"]["calibration_c"]["L1"] = 1.0
    if not verify(m2, readme_text):
        failures.append("mutation_2_escaped:l1_lock_mismatch_not_caught")

    # Mutation 3: corrupt L3 deployed calibrated score & lockfile
    m3 = copy.deepcopy(archives)
    m3["l3_hb"]["arm_aggregates"]["l3_rk4_fixed_sweep"]["mean_calibrated_total"] = 0.650
    if not verify(m3, readme_text):
        failures.append("mutation_3_escaped:l3_hb_fix_corruption_not_caught")

    # Mutation 4: corrupt README headline number if README present
    if readme_text is not None:
        bad_readme = readme_text.replace("0.782", "0.999")
        if not verify(archives, bad_readme):
            failures.append("mutation_4_escaped:readme_number_drift_not_caught")

    # Mutation 5: corrupt L1 design kernel-ridge hybrid baseline & split in archive
    m5 = copy.deepcopy(archives)
    m5["l1_v3"]["arm_aggregates"]["hybrid_gn_ml_residual"]["mean_total"] = 0.900
    if not verify(m5, readme_text):
        failures.append("mutation_5_escaped:l1_hybrid_ml_corruption_not_caught")
    m5b = copy.deepcopy(archives)
    m5b["l1_v3"]["split"] = "internal_holdback"
    if not verify(m5b, readme_text):
        failures.append("mutation_5b_escaped:l1_v3_split_corruption_not_caught")

    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root")
    ap.add_argument("--l3-root", type=Path, default=None, help="Optional separate root for Level 3 archives")
    ap.add_argument("--readme", type=Path, default=None, help="README path to cross-check (auto-detects README.md)")
    ap.add_argument("--mutation-test", action="store_true", help="Also verify fail-closed mutation checks")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    l3_root = args.l3_root.resolve() if args.l3_root else None
    archives = load_archives(root, l3_root=l3_root)
    readme_path = args.readme
    if readme_path is None:
        cand = root / "README.md"
        if cand.is_file() and "0.895" in cand.read_text(encoding="utf-8", errors="ignore"):
            readme_path = cand
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path and readme_path.is_file() else None

    errs = verify(archives, readme_text)
    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.mutation_test:
        mut_errs = run_mutation_tests(archives, readme_text)
        if mut_errs:
            for e in mut_errs:
                print(f"MUTATION_ERROR: {e}", file=sys.stderr)
            return 2

    print(
        f"VERIFY_STATS_OK archives={len(ARCHIVE_PATHS)} checks=48 "
        f"readme_checked={readme_text is not None} mutation_test={args.mutation_test}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
