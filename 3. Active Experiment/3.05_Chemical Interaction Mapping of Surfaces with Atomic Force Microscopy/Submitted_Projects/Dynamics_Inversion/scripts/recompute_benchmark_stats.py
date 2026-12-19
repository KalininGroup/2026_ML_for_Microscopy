#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Regenerate and verify Challenge 3.5 benchmark tables and hypothesis tests from per-case scalar records.

Verifies every statistic supported by the per-case scalar archive (6-strategy held-out noisy means,
Wilcoxon p-values, bootstrap 95% CIs, Holm-adjusted p, paired reductions, bulk degradation counts,
clean held-out counts/means, all 18 out-of-model stress NRMSE cells + case #19 force + 2.443x PLL
phase ratio, all 12 held-out CoPc/Au(111) RMSEs + 5 sensitivity gauges, and calibration per-surface
consistency). Archived summary values requiring raw 970,610-point grids or preliminary no-inversion
traces (multiplier c, held-out PI coverage, preliminary ablation) are checked for schema presence
and documented as archived summaries.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mic_agent import afm_3_5_phase2_stats as st

ARM_TO_DISPLAY = {
    "uniform_4x4_tik": "Uniform grid (Tikhonov)",
    "uniform_4x4_sj": "Uniform grid (Sader-Jarvis)",
    "random_16_tik": "Random sampling",
    "coarse_to_fine_physics": "Full-depth adaptive XY",
    "adaptive_z_physics": "Adaptive-Z parametric",
    "physics_gp_adaptive_z": "Adaptive-Z operator GP",
}


def recompute_all(per_case: dict[str, Any]) -> dict[str, Any]:
    """Regenerate all table means, hypothesis tests, stress cells, real summaries, and calibration consistency."""
    dev_rows = [
        {k: r[k] for k in ("arm", "case_seed", "condition", "metrics", "failed")}
        for r in per_case["tuning_rows"]
    ]
    hb_rows = [
        {k: r[k] for k in ("arm", "case_seed", "condition", "metrics", "failed")}
        for r in per_case["held_out_synthetic_rows"]
    ]
    real_rows = [
        {k: r[k] for k in ("arm", "strategy_seed", "df_rmse_full_hz", "df_rmse_near_hz", "guard_hits", "failed")}
        for r in per_case["held_out_real_rows"]
    ]
    v = st.verdict(dev_rows, hb_rows, real_rows)

    # 1. Six-strategy held-out noisy group means (total, apex, bulk) & clean Adaptive-Z parametric
    noisy_by_arm: dict[str, list[dict[str, Any]]] = {}
    clean_by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in per_case["held_out_synthetic_rows"]:
        if r["condition"] == "noisy":
            noisy_by_arm.setdefault(r["arm"], []).append(r)
        else:
            clean_by_arm.setdefault(r["arm"], {})[r["case_seed"]] = r

    held_out_means = {
        ARM_TO_DISPLAY[arm]: {
            "total_nrmse_mean": float(np.mean([row["metrics"]["total_nrmse"] for row in rows])),
            "apex_nrmse_mean": float(np.mean([row["metrics"]["apex_nrmse"] for row in rows])),
            "bulk_nrmse_mean": float(np.mean([row["metrics"]["bulk_nrmse"] for row in rows])),
        }
        for arm, rows in noisy_by_arm.items()
    }

    seeds_hb = sorted(clean_by_arm["uniform_4x4_tik"])
    clean_tot_rel = [
        100.0 * (clean_by_arm["uniform_4x4_tik"][s]["metrics"]["total_nrmse"] - clean_by_arm["adaptive_z_physics"][s]["metrics"]["total_nrmse"])
        / clean_by_arm["uniform_4x4_tik"][s]["metrics"]["total_nrmse"]
        for s in seeds_hb
    ]
    clean_apx_rel = [
        100.0 * (clean_by_arm["uniform_4x4_tik"][s]["metrics"]["apex_nrmse"] - clean_by_arm["adaptive_z_physics"][s]["metrics"]["apex_nrmse"])
        / clean_by_arm["uniform_4x4_tik"][s]["metrics"]["apex_nrmse"]
        for s in seeds_hb
    ]
    clean_wins = sum(1 for x in clean_tot_rel if x > 0.0)

    # 2. All 18 out-of-model stress NRMSE cells + force safety + PLL phase ratio
    stress_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in per_case["stress_rows"]:
        stress_groups.setdefault((r["condition"], r["arm"]), []).append(r)

    def _smean(cond: str, arm: str, key: str) -> float:
        return float(np.mean([r["metrics"][key] for r in stress_groups[(cond, arm)]]))

    stress_map = {
        "non_morse_yukawa_r6": "short_range_non_morse",
        "bulk_law_mismatch": "bulk_form_mismatch",
        "drift_and_2x_z_lag": "drift_lag",
    }
    stress_cells: dict[str, dict[str, dict[str, float]]] = {}
    for pub_cond, raw_cond in stress_map.items():
        stress_cells[pub_cond] = {}
        for arm in ("adaptive_z_physics", "physics_gp_adaptive_z", "uniform_4x4_tik"):
            stress_cells[pub_cond][ARM_TO_DISPLAY[arm]] = {
                "total_nrmse": _smean(raw_cond, arm, "total_nrmse"),
                "apex_nrmse": _smean(raw_cond, arm, "apex_nrmse"),
            }

    nm_phys_rows = stress_groups[("short_range_non_morse", "adaptive_z_physics")]
    nm_force_ok = sum(1 for r in nm_phys_rows if r["metrics"]["force_ok"])
    nm_gp_force_ok = sum(1 for r in stress_groups[("short_range_non_morse", "physics_gp_adaptive_z")] if r["metrics"]["force_ok"])
    nm_case19 = [r for r in nm_phys_rows if r["case_seed"] == 19][0]["diagnostics"]["max_abs_force_nn"]

    tik_tuning_phase = float(np.mean([
        r["diagnostics"]["mean_phase_residual_rms_rad"]
        for r in per_case["tuning_rows"]
        if r["arm"] == "uniform_4x4_tik" and r["condition"] == "noisy"
    ]))
    tik_stress_phase = float(np.mean([
        r["diagnostics"]["mean_phase_residual_rms_rad"]
        for r in stress_groups[("drift_lag", "uniform_4x4_tik")]
    ]))
    dl_tik_tot = stress_cells["drift_and_2x_z_lag"]["Uniform grid (Tikhonov)"]["total_nrmse"]
    dl_phys_tot = stress_cells["drift_and_2x_z_lag"]["Adaptive-Z parametric"]["total_nrmse"]

    # 3. All 12 held-out experimental CoPc/Au(111) RMSEs + 5 Uniform Tikhonov sensitivity gauges
    real_by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in per_case["held_out_real_rows"]:
        real_by_arm.setdefault(r["arm"], []).append(r)
    real_df_means: dict[str, dict[str, float]] = {}
    for arm, rows in real_by_arm.items():
        key = "Random sampling (5-rep descriptive mean)" if arm == "random_16_tik" else ARM_TO_DISPLAY[arm]
        real_df_means[key] = {
            "full": float(np.mean([row["df_rmse_full_hz"] for row in rows])),
            "near": float(np.mean([row["df_rmse_near_hz"] for row in rows])),
        }
    tik_real_full = real_df_means["Uniform grid (Tikhonov)"]["full"]
    c2f_real_full = real_df_means["Full-depth adaptive XY"]["full"]
    c2f_real_drop_pct = 100.0 * (1.0 - c2f_real_full / tik_real_full)
    tik_gauges = real_by_arm["uniform_4x4_tik"][0]["gauges_sensitivity_only"]
    total_guard_hits = sum(int(r["guard_hits"]) for r in per_case["held_out_real_rows"])

    # 4. Calibration per-surface consistency (pooled mean, case #28, leave-one-out range)
    cal = per_case["calibration_gp_summary"]
    per_surf = cal["per_surface"]
    if len(per_surf) != 10:
        raise ValueError(f"Expected 10 calibration surfaces, got {len(per_surf)}")
    cal_pooled_cov_pct = 100.0 * float(np.mean([row["coverage"] for row in per_surf]))
    cal_case28 = [row for row in per_surf if row["case_id"] == 28][0]["coverage"] * 100.0
    cal_loo_min = float(min(row["leave_one_out_c"] for row in per_surf))
    cal_loo_max = float(max(row["leave_one_out_c"] for row in per_surf))

    # 5. Primary hypothesis tests from afm_3_5_phase2_stats.verdict
    gp_v = v["per_contender"]["physics_gp_adaptive_z"]
    ap_v = v["per_contender"]["adaptive_z_physics"]
    gp_apx_tik = gp_v["holdback_components"]["apex_nrmse|uniform_4x4_tik"]
    gp_apx_rand = gp_v["holdback_components"]["apex_nrmse|random_16_tik"]
    gp_tot_tik = gp_v["holdback_components"]["total_nrmse|uniform_4x4_tik"]
    gp_dev_apx = gp_v["dev_components"]["apex_nrmse|uniform_4x4_tik"]
    gp_dev_tot = gp_v["dev_components"]["total_nrmse|uniform_4x4_tik"]
    ap_dev_apx = ap_v["dev_components"]["apex_nrmse|uniform_4x4_tik"]
    ap_dev_tot = ap_v["dev_components"]["total_nrmse|uniform_4x4_tik"]

    return {
        "promotion_passed": bool(v["promotion_passed"]),
        "holm_p_adaptive_z_parametric": float(ap_v["p_holm"]),
        "holm_p_adaptive_z_operator_gp": float(gp_v["p_holm"]),
        "held_out_means": held_out_means,
        "gp_apex_vs_tik_paired_pct": 100.0 * float(gp_apx_tik["mean_rel_reduction"]),
        "gp_apex_vs_tik_ci95_lo_pct": 100.0 * float(gp_apx_tik["ci95_rel_reduction"][0]),
        "gp_apex_vs_tik_ci95_hi_pct": 100.0 * float(gp_apx_tik["ci95_rel_reduction"][1]),
        "gp_apex_vs_tik_wilcoxon_p": float(gp_apx_tik["p_wilcoxon"]),
        "gp_apex_vs_tik_wins": int(gp_apx_tik["wins"]),
        "gp_apex_vs_rand_paired_pct": 100.0 * float(gp_apx_rand["mean_rel_reduction"]),
        "gp_apex_vs_rand_wilcoxon_p": float(gp_apx_rand["p_wilcoxon"]),
        "gp_apex_vs_rand_wins": int(gp_apx_rand["wins"]),
        "gp_total_vs_tik_paired_pct": 100.0 * float(gp_tot_tik["mean_rel_reduction"]),
        "gp_bulk_degraded_gt5pct": int(gp_v["bulk"]["n_seeds_degraded_gt_5pct_or_undefined"]),
        "phys_bulk_degraded_gt5pct": int(ap_v["bulk"]["n_seeds_degraded_gt_5pct_or_undefined"]),
        "gp_tuning_apex_wins": int(gp_dev_apx["wins"]),
        "gp_tuning_total_wins": int(gp_dev_tot["wins"]),
        "phys_tuning_apex_wins": int(ap_dev_apx["wins"]),
        "phys_tuning_total_wins": int(ap_dev_tot["wins"]),
        "phys_clean_wins": int(clean_wins),
        "phys_clean_total_paired_pct": float(np.mean(clean_tot_rel)),
        "phys_clean_apex_paired_pct": float(np.mean(clean_apx_rel)),
        "real_df_means": real_df_means,
        "real_c2f_df_drop_pct": float(c2f_real_drop_pct),
        "real_guard_hits": int(total_guard_hits),
        "real_tik_gauges": tik_gauges,
        "stress_cells": stress_cells,
        "stress_nm_phys_force_ok": int(nm_force_ok),
        "stress_nm_gp_force_ok": int(nm_gp_force_ok),
        "stress_nm_phys_case19_force_nn": float(nm_case19),
        "stress_dl_phys_drop_pct": 100.0 * (1.0 - dl_phys_tot / dl_tik_tot),
        "stress_dl_phase_base_rad": tik_tuning_phase,
        "stress_dl_phase_lag_rad": tik_stress_phase,
        "stress_dl_phase_ratio": float(tik_stress_phase / tik_tuning_phase),
        "cal_c_stored": float(cal["c_multiplier"]),
        "cal_n_grid_points_total": int(cal["n_grid_points_total"]),
        "cal_pooled_cov_pct": cal_pooled_cov_pct,
        "cal_case28_cov_pct": cal_case28,
        "cal_loo_c_min": cal_loo_min,
        "cal_loo_c_max": cal_loo_max,
    }


def _check_close(name: str, got: float, exp: float, tol: float) -> None:
    if not math.isclose(float(got), float(exp), rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"Mismatch on {name}: recomputed={got} vs summary={exp} (tol={tol})")


def _check_eq(name: str, got: Any, exp: Any) -> None:
    if got != exp:
        raise AssertionError(f"Mismatch on {name}: recomputed={got!r} vs summary={exp!r}")


def verify_against_summary(recomputed: dict[str, Any], summary: dict[str, Any]) -> None:
    """Assert every regenerated statistic and count matches its published field in benchmark_summary.json."""
    hb_s = summary["held_out_synthetic_noisy_n20"]
    gp_s = hb_s["Adaptive-Z operator GP"]
    ap_s = hb_s["Adaptive-Z parametric"]
    rf_root = summary["held_out_real_copc_16_tiles"]
    rf_df = rf_root["df_rmse_hz"]
    rf_g = rf_root["uniform_tikhonov_sensitivity_gauges_no_energy_truth"]
    st_root = summary["out_of_model_stress_n10_reusing_tuning_surfaces"]
    cal_s = summary["prediction_interval_calibration"]
    tun_s = summary["tuning_diagnostics_n10_noisy"]

    # 1. Hypothesis verdict + counts directly against published fields
    _check_eq("promotion_passed", recomputed["promotion_passed"], summary["hypothesis_verdict"]["overall_promotion_passed"])
    _check_close("holm_p_param", recomputed["holm_p_adaptive_z_parametric"], summary["hypothesis_verdict"]["holm_adjusted_p_adaptive_z_parametric"], 1e-6)
    _check_close("holm_p_gp", recomputed["holm_p_adaptive_z_operator_gp"], summary["hypothesis_verdict"]["holm_adjusted_p_adaptive_z_operator_gp"], 1e-6)
    _check_eq("gp_apex_wins_tik", recomputed["gp_apex_vs_tik_wins"], gp_s["apex_wins_vs_uniform_tik"])
    _check_eq("gp_apex_wins_rand", recomputed["gp_apex_vs_rand_wins"], gp_s["apex_wins_vs_random"])
    _check_eq("gp_bulk_deg", recomputed["gp_bulk_degraded_gt5pct"], gp_s["noisy_bulk_degraded_gt5pct_count"])
    _check_eq("phys_bulk_deg", recomputed["phys_bulk_degraded_gt5pct"], ap_s["noisy_bulk_degraded_gt5pct_count"])
    _check_eq("phys_clean_wins", recomputed["phys_clean_wins"], ap_s["clean_wins_vs_uniform_tik"])
    _check_eq("gp_tuning_apex_wins", recomputed["gp_tuning_apex_wins"], gp_s["tuning_noisy_apex_wins_vs_uniform_tik"])
    _check_eq("gp_tuning_total_wins", recomputed["gp_tuning_total_wins"], tun_s["full_gp_total_wins"])
    _check_eq("phys_tuning_apex_wins", recomputed["phys_tuning_apex_wins"], tun_s["full_param_apex_wins"])
    _check_eq("phys_tuning_total_wins", recomputed["phys_tuning_total_wins"], tun_s["full_param_total_wins"])

    # 2. All 18 held-out noisy group means (6 strategies x 3 endpoints) — tight 1e-6 full-precision check
    for strat, vals in recomputed["held_out_means"].items():
        for key in ("total_nrmse_mean", "apex_nrmse_mean", "bulk_nrmse_mean"):
            _check_close(f"hb.{strat}.{key}", vals[key], hb_s[strat][key], 1e-6)

    # 3. Paired statistics, CIs, Wilcoxon p-values, clean reductions
    _check_close("gp_apex_pct_tik", recomputed["gp_apex_vs_tik_paired_pct"], gp_s["apex_paired_reduction_vs_uniform_tik_pct"], 1e-5)
    _check_close("gp_apex_ci_lo", recomputed["gp_apex_vs_tik_ci95_lo_pct"], gp_s["apex_paired_ci95_low_pct"], 1e-5)
    _check_close("gp_apex_ci_hi", recomputed["gp_apex_vs_tik_ci95_hi_pct"], gp_s["apex_paired_ci95_high_pct"], 1e-5)
    _check_close("gp_apex_p_tik", recomputed["gp_apex_vs_tik_wilcoxon_p"], gp_s["apex_unadjusted_wilcoxon_p_vs_tik"], 1e-6)
    _check_close("gp_apex_pct_rand", recomputed["gp_apex_vs_rand_paired_pct"], gp_s["apex_paired_reduction_vs_random_pct"], 1e-5)
    _check_close("gp_apex_p_rand", recomputed["gp_apex_vs_rand_wilcoxon_p"], gp_s["apex_unadjusted_wilcoxon_p_vs_random"], 1e-6)
    _check_close("gp_total_pct_tik", recomputed["gp_total_vs_tik_paired_pct"], gp_s["total_paired_change_vs_uniform_tik_pct"], 1e-5)
    _check_close("phys_clean_tot_pct", recomputed["phys_clean_total_paired_pct"], ap_s["clean_total_paired_reduction_pct"], 1e-5)
    _check_close("phys_clean_apx_pct", recomputed["phys_clean_apex_paired_pct"], ap_s["clean_apex_paired_reduction_pct"], 1e-5)

    # 4. All 12 experimental CoPc/Au(111) RMSEs + reduction + boundary violations + 5 sensitivity gauges
    _check_eq("real_guard_hits", recomputed["real_guard_hits"], rf_root["boundary_violations"])
    for strat, vals in recomputed["real_df_means"].items():
        _check_close(f"real.{strat}.full", vals["full"], rf_df[strat]["full"], 1e-6)
        _check_close(f"real.{strat}.near", vals["near"], rf_df[strat]["near"], 1e-6)
    _check_close("real_c2f_drop_pct", recomputed["real_c2f_df_drop_pct"], rf_df["Full-depth adaptive XY"]["reduction_vs_uniform_tik_pct"], 1e-5)
    g = recomputed["real_tik_gauges"]
    _check_close("gauge_p1", g["bulk_p1"]["min_u_apex_mev"], rf_g["min_u_apex_p1_mev"], 1e-5)
    _check_close("gauge_p2", g["bulk_p2"]["min_u_apex_mev"], rf_g["min_u_apex_p2_mev"], 1e-5)
    _check_close("gauge_bare_au", g["bare_au_wang"]["min_u_apex_mev"], rf_g["min_u_apex_bare_au_mev"], 1e-5)
    _check_close("gauge_sj_shift", g["raw_sj_D_shift_mean"]["min_u_total_ev"], rf_g["min_u_total_sj_shifted_ev"], 1e-5)
    _check_close("gauge_sj_unsh", g["raw_sj_unshifted_closest"]["min_u_total_ev"], rf_g["min_u_total_sj_unshifted_ev"], 1e-5)

    # 5. All 18 out-of-model stress NRMSE cells + force safety + PLL phase ratio
    for pub_cond, strat_map in recomputed["stress_cells"].items():
        for strat, vals in strat_map.items():
            _check_close(f"stress.{pub_cond}.{strat}.total", vals["total_nrmse"], st_root[pub_cond][strat]["total_nrmse"], 1e-6)
            _check_close(f"stress.{pub_cond}.{strat}.apex", vals["apex_nrmse"], st_root[pub_cond][strat]["apex_nrmse"], 1e-6)
    nm_p = st_root["non_morse_yukawa_r6"]["Adaptive-Z parametric"]
    nm_g = st_root["non_morse_yukawa_r6"]["Adaptive-Z operator GP"]
    dl_p = st_root["drift_and_2x_z_lag"]["Adaptive-Z parametric"]
    dl_t = st_root["drift_and_2x_z_lag"]["Uniform grid (Tikhonov)"]
    _check_eq("stress_nm_phys_force_ok", recomputed["stress_nm_phys_force_ok"], nm_p["force_safe_count"])
    _check_eq("stress_nm_gp_force_ok", recomputed["stress_nm_gp_force_ok"], nm_g["force_safe_count"])
    _check_close("stress_nm_case19_f", recomputed["stress_nm_phys_case19_force_nn"], nm_p["exceedance_case_19_max_force_nn"], 1e-6)
    _check_close("stress_dl_drop_pct", recomputed["stress_dl_phys_drop_pct"], dl_p["group_mean_total_reduction_vs_tik_pct"], 1e-5)
    _check_close("stress_dl_phase_base", recomputed["stress_dl_phase_base_rad"], dl_t["pll_phase_rms_tuning_baseline_rad"], 1e-6)
    _check_close("stress_dl_phase_lag", recomputed["stress_dl_phase_lag_rad"], dl_t["pll_phase_rms_stress_lag_rad"], 1e-6)
    _check_close("stress_dl_phase_ratio", recomputed["stress_dl_phase_ratio"], dl_t["pll_phase_rms_ratio"], 1e-5)

    # 6. Calibration per-surface consistency + archived held-out interval & preliminary summary schema/range checks
    _check_eq("cal_n_grid_points", recomputed["cal_n_grid_points_total"], cal_s["n_grid_points_total"])
    _check_close("cal_c_stored", recomputed["cal_c_stored"], cal_s["calibrated_scale_c"], 1e-6)
    _check_close("cal_pooled_cov_pct", recomputed["cal_pooled_cov_pct"], cal_s["calibration_pooled_u_total_coverage_pct"], 1e-6)
    _check_close("cal_case28_cov_pct", recomputed["cal_case28_cov_pct"], cal_s["outlier_case_28_coverage_pct"], 1e-5)
    _check_close("cal_loo_c_min", recomputed["cal_loo_c_min"], cal_s["leave_one_out_c_min"], 1e-6)
    _check_close("cal_loo_c_max", recomputed["cal_loo_c_max"], cal_s["leave_one_out_c_max"], 1e-6)

    # 7. Schema-presence & physical range checks for archived-only summary fields (fail closed if deleted or zeroed)
    hb_cov_tot = float(cal_s["held_out_n20_u_total_coverage_pct"])
    hb_cov_apx = float(cal_s["held_out_n20_u_apex_diagnostic_coverage_pct"])
    if not (50.0 <= hb_cov_tot <= 100.0):
        raise AssertionError(f"Invalid archived held_out_n20_u_total_coverage_pct={hb_cov_tot}")
    if not (50.0 <= hb_cov_apx <= 100.0):
        raise AssertionError(f"Invalid archived held_out_n20_u_apex_diagnostic_coverage_pct={hb_cov_apx}")
    if "preliminary_dynamics_ablation" not in summary:
        raise AssertionError("Missing required archived block: preliminary_dynamics_ablation")
    pda = summary["preliminary_dynamics_ablation"]
    for req_sub in ("synthetic_n10", "experimental_copc_16_prelim_tiles"):
        if req_sub not in pda or not isinstance(pda[req_sub], dict):
            raise AssertionError(f"Missing archived preliminary block: {req_sub}")
    if float(pda["synthetic_n10"]["clean_paired_total_reduction_pct"]) <= 0.0:
        raise AssertionError("Archived preliminary clean_paired_total_reduction_pct must be > 0")
    if float(pda["experimental_copc_16_prelim_tiles"]["df_rmse_reduction_pct"]) <= 0.0:
        raise AssertionError("Archived preliminary experimental df_rmse_reduction_pct must be > 0")
    if "exact_bulk_diagnostic_total_nrmse" not in tun_s or float(tun_s["exact_bulk_diagnostic_total_nrmse"]) <= 0.0:
        raise AssertionError("Missing or invalid exact_bulk_diagnostic_total_nrmse")
    if "held_out_safety" not in summary or int(summary["held_out_safety"]["synthetic_runs_within_force_and_stiffness_bounds"]) != 240:
        raise AssertionError("Missing or invalid held_out_safety count")


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate and verify Challenge 3.5 benchmark statistics.")
    ap.add_argument("--per-case", type=Path, default=Path("results/per_case_metrics.json"))
    ap.add_argument("--summary", type=Path, default=Path("results/benchmark_summary.json"))
    args = ap.parse_args()

    per_case = json.loads(args.per_case.read_text(encoding="utf-8"))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    recomputed = recompute_all(per_case)
    verify_against_summary(recomputed, summary)
    print(
        "PASS: regenerated and verified all 6-strategy held-out means, paired tests, Holm p, "
        "18 stress cells, 12 experimental RMSEs + 5 gauges, and 10-surface calibration consistency."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
