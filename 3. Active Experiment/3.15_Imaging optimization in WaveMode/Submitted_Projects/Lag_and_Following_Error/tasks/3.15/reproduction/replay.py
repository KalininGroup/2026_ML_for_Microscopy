"""Offline recorded-result replay for Task 3.15 (WaveMode paired-direction diagnostics).

Python 3.10+ standard library only, no arguments, working-directory independent.
Verifies evidence SHA-256 digests and recalculates held-out predictor MAEs,
baseline comparisons, model gate failure, exact 18-assignment size-stratified
permutation tests, and 11-scan orientation/limit diagnostics from saved rows.
Rejects tampering even under `python -O`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent

DIGESTS = {
    "heldout_predictions.csv": "c4c64d4b52538ef7dfe6039162ba6f081d7327cdb6235715e5b098b7b8b28c94",
    "angle_scans.csv": "fac969c993d8e5c28aa8cfe8c0e106760790d320d222e680a7381ed145b54ccd",
    "scan_diagnostics.csv": "6561695d5de1e7035888b149aa0cf04e42d54f83ba492b64bdfeae4ccc7c67ec",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_verified_csv(filename: str) -> list[dict[str, str]]:
    path = HERE / filename
    require(path.is_file(), f"missing evidence file: {filename}")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == DIGESTS[filename], f"SHA-256 mismatch for {filename}: {digest}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def stratified_effect(values: list[float], labels: list[bool], groups: list[int]) -> float:
    n = len(values)
    total = 0.0
    for g in sorted(set(groups)):
        hi = [v for v, lb, gr in zip(values, labels, groups) if gr == g and lb]
        lo = [v for v, lb, gr in zip(values, labels, groups) if gr == g and not lb]
        require(bool(hi) and bool(lo), f"empty stratum for group {g}")
        weight = (len(hi) + len(lo)) / n
        total += weight * (mean(hi) - mean(lo))
    return total


def exact_permutation(values: list[float], labels: list[bool], groups: list[int]) -> tuple[float, float, int]:
    choices = []
    for g in sorted(set(groups)):
        idx = [i for i, gr in enumerate(groups) if gr == g]
        n_high = sum(1 for i in idx if labels[i])
        choices.append(list(itertools.combinations(idx, n_high)))
    observed = stratified_effect(values, labels, groups)
    permuted = []
    for assignment in itertools.product(*choices):
        cand = [False] * len(values)
        for selected in assignment:
            for i in selected:
                cand[i] = True
        permuted.append(stratified_effect(values, cand, groups))
    p_exact = sum(abs(x) >= abs(observed) - 1e-12 for x in permuted) / len(permuted)
    return observed, p_exact, len(permuted)


def verify() -> dict:
    hp_rows = load_verified_csv("heldout_predictions.csv")
    ang_rows = load_verified_csv("angle_scans.csv")
    diag_rows = load_verified_csv("scan_diagnostics.csv")

    require(len(hp_rows) == 8, f"expected 8 held-out rows, found {len(hp_rows)}")
    require(len(ang_rows) == 7, f"expected 7 angle rows, found {len(ang_rows)}")
    require(len(diag_rows) == 11, f"expected 11 diagnostic rows, found {len(diag_rows)}")

    # Cross-check scan IDs and split sizes
    diag_ids = {r["scan_id"]: r for r in diag_rows}
    require(len(diag_ids) == 11, "duplicate scan_id in scan_diagnostics.csv")
    dev_count = sum(r["split"] == "development" for r in diag_rows)
    held_ids = {r["scan_id"] for r in diag_rows if r["split"] == "heldout"}
    require(dev_count == 3 and len(held_ids) == 8, f"invalid split counts: dev={dev_count}, heldout={len(held_ids)}")
    require({r["scan_id"] for r in hp_rows} == held_ids, "heldout_predictions.csv scan IDs do not match split")
    require({r["scan_id"] for r in ang_rows}.issubset(diag_ids), "angle_scans.csv has unknown scan_id")

    # 1. Held-out model vs baseline normalized MAE (matches fit_model.py lines 201-233)
    scales_lag = {float(r["lag_scale_nm"]) for r in hp_rows}
    scales_fol = {float(r["following_scale_nm"]) for r in hp_rows}
    require(len(scales_lag) == 1 and len(scales_fol) == 1, "inconsistent normalization scales across held-out rows")

    predictors = {
        "feedback_model": ("lag_model_nm", "following_model_nm"),
        "constant": ("lag_constant_baseline_nm", "following_constant_baseline_nm"),
        "slope_speed": ("lag_speed_baseline_nm", "following_slope_speed_baseline_nm"),
    }
    mae_table: dict[str, dict[str, float]] = {}
    for name, (lag_col, fol_col) in predictors.items():
        lag_errs = [
            abs(float(r[lag_col]) - float(r["lag_observed_nm"])) / float(r["lag_scale_nm"])
            for r in hp_rows
        ]
        fol_errs = [
            abs(float(r[fol_col]) - float(r["following_observed_nm"])) / float(r["following_scale_nm"])
            for r in hp_rows
        ]
        mae_table[name] = {
            "lag": mean(lag_errs),
            "following": mean(fol_errs),
            "combined": mean(lag_errs + fol_errs),
        }

    best_baseline = min(("constant", "slope_speed"), key=lambda k: mae_table[k]["combined"])
    require(best_baseline == "slope_speed", f"unexpected best baseline: {best_baseline}")
    best_by_target = {
        t: min(mae_table[b][t] for b in ("constant", "slope_speed"))
        for t in ("lag", "following")
    }
    combined_pass = mae_table["feedback_model"]["combined"] <= 0.8 * mae_table[best_baseline]["combined"]
    lag_improves = mae_table["feedback_model"]["lag"] < best_by_target["lag"]
    following_improves = mae_table["feedback_model"]["following"] < best_by_target["following"]
    model_pass = combined_pass and lag_improves and following_improves

    require(round(mae_table["feedback_model"]["lag"], 3) == 0.730, "feedback_model lag MAE mismatch")
    require(round(mae_table["feedback_model"]["following"], 3) == 1.149, "feedback_model following MAE mismatch")
    require(round(mae_table["feedback_model"]["combined"], 3) == 0.940, "feedback_model combined MAE mismatch")
    require(round(mae_table["constant"]["lag"], 3) == 1.707, "constant lag MAE mismatch")
    require(round(mae_table["constant"]["following"], 3) == 0.309, "constant following MAE mismatch")
    require(round(mae_table["constant"]["combined"], 3) == 1.008, "constant combined MAE mismatch")
    require(round(mae_table["slope_speed"]["lag"], 3) == 1.435, "slope_speed lag MAE mismatch")
    require(round(mae_table["slope_speed"]["following"], 3) == 0.269, "slope_speed following MAE mismatch")
    require(round(mae_table["slope_speed"]["combined"], 3) == 0.852, "slope_speed combined MAE mismatch")

    # Preserve negative gate result: lag improves, following & combined worsen -> FAIL
    require(lag_improves is True, "expected feedback model lag MAE lower than baselines")
    require(following_improves is False, "expected feedback model following MAE worse than baselines")
    require(model_pass is False, "expected model gate FAIL")

    # 2. Exploratory 7-map filename-angle exact size-stratified permutation check
    labels = [r["high_group"] == "True" for r in ang_rows]
    groups = [int(round(float(r["width_um"]))) for r in ang_rows]
    require(sum(labels) == 4 and len(labels) - sum(labels) == 3, "expected 4 high-angle and 3 low-angle scans")
    require(groups.count(5) == 4 and groups.count(20) == 3, "expected 4x 5um and 3x 20um scans")

    expected_angle = {
        "aligned_disagreement_rms_nm": (5.686, 2.074, 3.537, 2.74, 0.111),
        "following_rms_nm": (0.735, 0.148, 0.665, 4.95, 0.222),
        "absolute_lag_nm": (55.922, 32.965, 20.477, 1.70, 0.056),
        "slope_matched_abs_difference_nm": (6.125, 2.963, 3.084, 2.07, 0.056),
    }
    angle_summary: dict[str, dict] = {}
    for metric, exp in expected_angle.items():
        vals = [float(r[metric]) for r in ang_rows]
        hi_mean = mean(v for v, lb in zip(vals, labels) if lb)
        lo_mean = mean(v for v, lb in zip(vals, labels) if not lb)
        effect, p_exact, nperm = exact_permutation(vals, labels, groups)
        ratio = hi_mean / lo_mean
        require(nperm == 18, f"expected 18 exact permutations, got {nperm}")
        require(round(hi_mean, 3) == exp[0], f"{metric} high_mean mismatch: {hi_mean}")
        require(round(lo_mean, 3) == exp[1], f"{metric} low_mean mismatch: {lo_mean}")
        require(round(effect, 3) == exp[2], f"{metric} stratified effect mismatch: {effect}")
        require(round(ratio, 2) == exp[3], f"{metric} ratio mismatch: {ratio}")
        require(round(p_exact, 3) == exp[4], f"{metric} exact p mismatch: {p_exact}")
        angle_summary[metric] = {
            "high_mean_nm": round(hi_mean, 3),
            "low_mean_nm": round(lo_mean, 3),
            "stratified_effect_nm": round(effect, 3),
            "ratio": round(ratio, 2),
            "exact_p": round(p_exact, 3),
            "permutations": nperm,
        }

    # 3. 11-scan orientation and recorded-scan limit checks
    stored_gt_rev = sum(float(r["stored_corr"]) > float(r["reverse_corr"]) for r in diag_rows)
    aligned_vals = [float(r["aligned_disagreement_rms_nm"]) for r in diag_rows]
    noise_vals = [float(r["independent_hf_noise_sigma_nm"]) for r in diag_rows]
    abs_lag_nm = [abs(float(r["lag_nm"])) for r in diag_rows]
    abs_lag_ms = [abs(float(r["lag_ms"])) for r in diag_rows]

    require(stored_gt_rev == 11, f"expected stored_corr > reverse_corr on 11/11, got {stored_gt_rev}")
    require(all(x <= 10.0 for x in aligned_vals), "aligned disagreement exceeded 10 nm limit")
    require(all(x <= 2.0 for x in noise_vals), "hf noise exceeded 2 nm limit")
    require(round(max(aligned_vals), 2) == 7.50, f"unexpected max aligned RMS: {max(aligned_vals)}")
    require(round(max(noise_vals), 2) == 0.38, f"unexpected max hf noise: {max(noise_vals)}")

    return {
        "task": "3.15",
        "scope": "paired_direction_diagnostics_and_failed_feedback_model_gate_no_speed_claim",
        "counts": {
            "total_paired_scans": len(diag_rows),
            "development_scans": dev_count,
            "heldout_scans": len(hp_rows),
            "angle_subset_scans": len(ang_rows),
            "exact_permutations": 18,
        },
        "heldout_normalized_mae": {
            k: {m: round(v, 3) for m, v in d.items()} for k, d in mae_table.items()
        },
        "model_gate": {
            "best_baseline": best_baseline,
            "lag_improves": lag_improves,
            "following_improves": following_improves,
            "combined_20pct_gain": combined_pass,
            "passed": model_pass,
        },
        "angle_association": angle_summary,
        "scan_diagnostics": {
            "stored_orientation_gt_mirrored": f"{stored_gt_rev}/11",
            "aligned_rms_le_10nm": f"{sum(x <= 10.0 for x in aligned_vals)}/11",
            "max_aligned_rms_nm": round(max(aligned_vals), 3),
            "hf_noise_le_2nm": f"{sum(x <= 2.0 for x in noise_vals)}/11",
            "max_hf_noise_nm": round(max(noise_vals), 3),
            "abs_lag_nm_range": [round(min(abs_lag_nm), 2), round(max(abs_lag_nm), 2)],
            "abs_lag_ms_range": [round(min(abs_lag_ms), 2), round(max(abs_lag_ms), 2)],
        },
        "limitations": {
            "faster_production_setting_validated": False,
            "causal_angle_effect_established": False,
            "controlled_speed_series_available": False,
            "isolated_z_drift_measurable_from_single_scan": False,
            "lag_residual_tradeoff": "feedback model lowers lag MAE (0.730 vs 1.435) but worsens following (1.149 vs 0.269) and combined MAE (0.940 vs 0.852)",
        },
    }


def main() -> int:
    try:
        summary = verify()
    except (OSError, ValueError, KeyError, ArithmeticError) as err:
        print(f"FAIL 3.15 {err}", file=sys.stderr)
        return 1
    m = summary["heldout_normalized_mae"]
    a = summary["angle_association"]["aligned_disagreement_rms_nm"]
    print(
        "PASS 3.15 "
        f"scope={summary['scope']} "
        f"scans=11(dev=3,heldout=8,angle=7) "
        f"model_gate=FAIL(combined={m['feedback_model']['combined']:.3f}_vs_slope_speed={m['slope_speed']['combined']:.3f},"
        f"lag={m['feedback_model']['lag']:.3f}_vs_{m['slope_speed']['lag']:.3f},"
        f"following={m['feedback_model']['following']:.3f}_vs_{m['slope_speed']['following']:.3f}) "
        f"angle_aligned={a['high_mean_nm']:.2f}_vs_{a['low_mean_nm']:.2f}nm(p={a['exact_p']:.3f})"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
