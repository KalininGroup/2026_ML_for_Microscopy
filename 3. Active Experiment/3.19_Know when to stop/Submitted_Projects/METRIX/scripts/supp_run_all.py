"""Run all METRIX supplementary / post-hoc analyses (Session 01, Challenge 3.19).

Deterministic; no refit or selection of T on outer data; frozen v1 results are
only read.  Writes results/supplementary/** and records frozen SHA256 hashes
before/after.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

from reliable_sem import supp_audit, supp_boundary, supp_common, supp_measurement, supp_policy, supp_reliability


def sha256_frozen(outer_dir: Path, inner_dir: Path):
    out = {}
    for directory in (outer_dir, inner_dir):
        if directory.exists():
            for path in sorted(directory.glob("*")):
                if path.is_file():
                    out[str(path)] = supp_common.sha256_file(path)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--v1-outer", default="results/v1_outer")
    parser.add_argument("--v1-inner", default="results/v1_inner")
    parser.add_argument("--output", default="results/supplementary")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    outer_dir = Path(args.v1_outer)
    inner_dir = Path(args.v1_inner)

    before = sha256_frozen(outer_dir, inner_dir)

    print("[1/7] Re-deriving frozen fold evidence with training-only guards...", flush=True)
    bundle = supp_common.build_supp_evidence(args.data, args.v1_outer)
    if not bundle["verified_against_frozen"]:
        raise SystemExit("ERROR: re-derived evidence does not match frozen rows; aborting supplementary run")
    print("      verified against frozen rows:", bundle["verification"]["rows_compared"], "rows;", flush=True)

    print("[2/7] (a) measurement checks / specimen bias / boundary decomposition...", flush=True)
    measurement = supp_measurement.run_measurement_analysis(bundle, out)

    print("[3/7] (b,h) reliability diagnostics / LOSO jackknife...", flush=True)
    reliability = supp_reliability.run_reliability_analysis(bundle, out)

    print("[4/7] (h) annotation-boundary sensitivity...", flush=True)
    boundary = supp_boundary.run_annotation_boundary_sensitivity(bundle, out)

    print("[5/7] (c,d,e) view effects / policy comparison / matched controls...", flush=True)
    policy = supp_policy.run_policy_comparison(bundle, out)
    view_effects = supp_policy.run_view_effect_analysis(bundle, out)
    controls = supp_policy.run_matched_controls(bundle, out)
    tgrid = supp_policy.run_immediate_abstain_threshold_grid(bundle, out)

    print("[6/7] (f) strict sequential replay audit...", flush=True)
    replay = supp_audit.run_replay_audit(bundle, out)

    print("[7/7] (g) provenance / inner-outer audit...", flush=True)
    provenance = supp_audit.run_provenance_audit(bundle, out)

    after = sha256_frozen(outer_dir, inner_dir)
    frozen_unchanged = before == after
    (out / "frozen-sha256-after.txt").write_text(
        "\n".join(f"{h}  {p}" for p, h in sorted(after.items())) + "\n", encoding="utf-8"
    )
    if not frozen_unchanged:
        raise SystemExit("ERROR: frozen results changed during supplementary run")

    adaptive_macro = next(r for r in policy["macro_rows"] if r["policy"] == "adaptive_upgrade_T070")
    pair_macro = next(r for r in policy["macro_rows"] if r["policy"] == "pair_fused_accept_all")
    immediate_macro = next(r for r in policy["macro_rows"] if r["policy"] == "pair_gate_immediate_abstain_no_upgrade")
    cost_reduction_pct = 100.0 * (
        adaptive_macro["total_cost_proxy"] - immediate_macro["total_cost_proxy"]
    ) / adaptive_macro["total_cost_proxy"]

    summary = {
        "supp_version": supp_common.SUPP_VERSION,
        "generated_by": "scripts/supp_run_all.py",
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "scope": "Supplementary / post-hoc analyses on frozen METRIX v1 predictions, masks and calibration; Standard Starter data only (3 specimens, 12 ROIs, 48 starter views); no Extended Dataset.",
        "outer_exposure_note": supp_common.OUTER_EXPOSURE_NOTE,
        "frozen_results_unchanged_sha256": frozen_unchanged,
        "frozen_files_hashed": len(before),
        "frozen_initial_sha256": before,
        "verification_against_frozen": bundle["verification"],
        "folds_meta": bundle["folds_meta"],
        "key_results": {
            "adaptive_primary_accepted_mae_pp": adaptive_macro["accepted_mae_pp"],
            "adaptive_primary_all_region_mae_pp": adaptive_macro["all_region_mae_pp"],
            "adaptive_primary_coverage": adaptive_macro["coverage"],
            "adaptive_primary_iou_accepted": adaptive_macro["accepted_iou"],
            "adaptive_primary_wrong_stop_all": adaptive_macro["wrong_stop_fraction_of_all"],
            "adaptive_primary_wrong_stop_accepted": adaptive_macro["wrong_stop_fraction_of_accepted"],
            "adaptive_primary_total_cost_proxy": adaptive_macro["total_cost_proxy"],
            "pair_all_region_mae_pp": pair_macro["all_region_mae_pp"],
            "pair_accepted_mae_pp": pair_macro["accepted_mae_pp"],
            "pair_total_cost_proxy": pair_macro["total_cost_proxy"],
            "always_high_cost_reference": supp_policy.ALWAYS_HIGH_COST,
            "policy_comparison_verification_all_match": policy["verification_vs_frozen"]["all_frozen_equivalents_match"],
            "replay_all_checks_passed": replay["all_checks_passed"],
            "replay_trace_rows": replay["n_trace_rows"],
            "replay_escalated_rois": replay["escalated_rois"],
            "provenance_all_checks_passed": provenance["all_checks_passed"],
            "measurement_threshold": {
                "pooled_mean_signed_se_low_raw_pp": measurement["calibration_diagnostics"]["pooled_mean_signed_se_low_raw_pp"],
                "pooled_mean_signed_se_low_calibrated_pp": measurement["calibration_diagnostics"]["pooled_mean_signed_se_low_calibrated_pp"],
                "per_specimen_mean_signed_error_pp": measurement["calibration_diagnostics"]["per_specimen_mean_signed_error_pp"],
            },
            "matched_cost_single_escalation": controls["single_escalation_matched_cost"]["adaptive_comparison"],
            "matched_cost_and_coverage_144": controls["matched_cost_and_coverage_144"]["adaptive_comparison"],
            "matched_coverage_only_pair_12": controls["matched_coverage_only_pair_cost_12"]["adaptive_comparison"],
            "immediate_abstain_vs_adaptive": {
                "policy": "pair_gate_immediate_abstain_no_upgrade",
                "status": "post-hoc / retrospective comparator on an already-exposed outer test; not frozen v1",
                "total_cost_proxy": immediate_macro["total_cost_proxy"],
                "adaptive_total_cost_proxy": adaptive_macro["total_cost_proxy"],
                "cost_proxy_reduction_pct": cost_reduction_pct,
                "n_accepted": immediate_macro["n_accepted"],
                "coverage": immediate_macro["coverage"],
                "accepted_mae_pp": immediate_macro["accepted_mae_pp"],
                "all_region_mae_pp": immediate_macro["all_region_mae_pp"],
                "accepted_iou": immediate_macro["accepted_iou"],
                "wrong_stop_fraction_of_all": immediate_macro["wrong_stop_fraction_of_all"],
                "wrong_stop_fraction_of_accepted": immediate_macro["wrong_stop_fraction_of_accepted"],
                "limitations": (
                    "cost proxy = dwell_s*1e6*pixel_count, not real acquisition time or electron dose; "
                    "wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro definitions per specimen); "
                    "coverage 11/12 not all; retrospective/post-hoc on an already-exposed outer test with effective n~3 specimens; "
                    "high-dwell upgrade changed no accept/abstain decision and flipped 0/12 tolerance statuses; "
                    "not a free or unconditional improvement"
                ),
            },
            "cluster_aware_reliability_D_low": reliability["cluster_aware_reliability"],
            "immediate_abstain_threshold_grid": {
                "scope": tgrid["scope"],
                "note": tgrid["note"],
                "thresholds": [r["decision_threshold"] for r in tgrid["threshold_grid"]],
                "rows_at_T070_immediate_matches_policy_row": (
                    next(r for r in tgrid["threshold_grid"] if abs(r["decision_threshold"] - 0.70) < 1e-9)["immediate_accepted_mae_pp"]
                    == immediate_macro["accepted_mae_pp"]
                ),
                "rows": tgrid["threshold_grid"],
            },
        },
        "outputs": sorted(
            p.name for p in out.iterdir() if p.is_file()
        ),
    }
    supp_common.write_json(out / "supp_summary.json", summary)
    supp_common.write_json(
        out / "supp_analysis_results.json",
        {
            "verification": bundle["verification"],
            "folds_meta": bundle["folds_meta"],
            "measurement_summary": {
                "specimen_bias_rows": measurement["specimen_bias_rows"],
                "calibration_diagnostics": measurement["calibration_diagnostics"],
                "boundary_decomposition_summary": measurement["boundary_decomposition_summary"],
                "threshold_sensitivity_summary": measurement["threshold_sensitivity_summary"],
            },
            "reliability_associations": reliability["associations"],
            "fraction_bins": reliability["fraction_bins"],
            "loso_jackknife": reliability["loso_jackknife"],
            "cluster_aware_reliability": reliability["cluster_aware_reliability"],
            "annotation_boundary_summary": boundary["summary_rows"],
            "policy_macro_rows": policy["macro_rows"],
            "view_effect_summary": view_effects["summary"],
            "matched_controls": {
                k: v for k, v in controls.items()
                if k
                in (
                    "adaptive_reference",
                    "single_escalation_matched_cost",
                    "matched_cost_and_coverage_144",
                    "matched_coverage_only_pair_cost_12",
                    "frozen_seeded_equal_cost_reference_seeds_0_19",
                )
            },
            "immediate_abstain_threshold_grid": tgrid,
            "replay_audit": {k: v for k, v in replay.items() if k != "trace_rows"},
            "provenance_audit": {k: v for k, v in provenance.items() if k != "provenance_table"},
            "provenance_table": provenance["provenance_table"],
        },
    )

    # Manifest of outputs with sha256 + row counts
    manifest_rows = []
    for path in sorted(out.glob("*")):
        if not path.is_file() or path.name == "supp_outputs_manifest.csv":
            continue
        rows = ""
        if path.suffix == ".csv":
            try:
                rows = str(len(supp_common.read_csv(path)))
            except Exception:
                rows = ""
        manifest_rows.append(
            {
                "file": path.name,
                "sha256": supp_common.sha256_file(path),
                "bytes": path.stat().st_size,
                "rows": rows,
                "generated_by": "scripts/supp_run_all.py",
                "version": supp_common.SUPP_VERSION,
            }
        )
    supp_common.write_csv(out / "supp_outputs_manifest.csv", manifest_rows)

    print("\nSupplementary run complete.")
    print(f"  verified against frozen rows: {bundle['verification']['rows_compared']}")
    print(f"  adaptive all-region MAE: {adaptive_macro['all_region_mae_pp']:.4f} pp; accepted MAE: {adaptive_macro['accepted_mae_pp']:.4f} pp")
    print(f"  pair all-region MAE: {pair_macro['all_region_mae_pp']:.4f} pp")
    print(f"  replay checks passed: {replay['all_checks_passed']}; provenance checks passed: {provenance['all_checks_passed']}")
    print(f"  frozen results unchanged: {frozen_unchanged} ({len(before)} files)")


if __name__ == "__main__":
    main()
