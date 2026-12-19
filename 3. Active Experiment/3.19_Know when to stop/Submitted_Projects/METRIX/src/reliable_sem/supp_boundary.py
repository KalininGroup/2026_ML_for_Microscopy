"""Supplementary (h): annotation-boundary sensitivity.

Perturbs the reference masks by +/-1 and +/-2 pixels (8-connected 3x3
structuring element; erosion shrinks carbide, dilation grows carbide; image
border treated as matrix for both) and recomputes reference fractions, IoU,
errors, wrong-stop flags and threshold crossings for frozen predictions and
accepted/abstain decisions.

The decisions and predictions are NOT refitted (they are label-free in frozen
v1), so coverage is unchanged.  The frozen SE offset is not refitted either.
This is an assumption-based sensitivity analysis, NOT corrected truth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from .supp_common import (
    OUTER_EXPOSURE_NOTE,
    SUPP_VERSION,
    aggregate_policy_rows,
    read_csv,
    write_csv,
    write_json,
)

FROZEN_POLICIES = (
    "training_mean",
    "METRIX_fixed_low",
    "METRIX_fixed_high",
    "METRIX_se_calibrated",
    "METRIX_pair",
    "METRIX_high_pair",
    "METRIX_adaptive",
)
PERTURBATIONS = (-2, -1, 0, 1, 2)


def perturb_reference(truth, k_px, structure=None):
    """k_px < 0: erode reference by |k_px| px; k_px > 0: dilate by k_px px."""
    if structure is None:
        structure = np.ones((3, 3), dtype=bool)
    if k_px < 0:
        return binary_erosion(truth, structure=structure, iterations=-k_px, border_value=0)
    if k_px > 0:
        return binary_dilation(truth, structure=structure, iterations=k_px, border_value=0)
    return truth.copy()


def _perturbation_label(k_px):
    if k_px < 0:
        return f"erode_{abs(k_px)}px"
    if k_px > 0:
        return f"dilate_{k_px}px"
    return "original"


def run_annotation_boundary_sensitivity(evidence_bundle, output_dir=None, tolerance_pp=5.0):
    frozen_rows = read_csv(Path(evidence_bundle["outer_dir"]) / "rows.csv")
    by_roi = {rec["roi"]: rec for rec in evidence_bundle["records"]}
    structure = np.ones((3, 3), dtype=bool)

    perturbed = {}
    ref_rows = []
    for rec in evidence_bundle["records"]:
        truth = rec["truth"]
        rois = {}
        for k_px in PERTURBATIONS:
            pert = perturb_reference(truth, k_px, structure)
            rois[k_px] = pert
            ref_rows.append(
                {
                    "roi": rec["roi"],
                    "specimen": rec["specimen"],
                    "k_px": k_px,
                    "perturbation": _perturbation_label(k_px),
                    "reference_fraction": float(pert.mean()),
                    "reference_px": int(pert.sum()),
                    "delta_vs_original_pp": 100.0 * (float(pert.mean()) - rec["truth_fraction"]),
                }
            )
        perturbed[rec["roi"]] = rois

    per_roi_rows = []
    for row in frozen_rows:
        policy = row["policy"]
        if policy not in FROZEN_POLICIES:
            continue
        rec = by_roi[row["roi"]]
        prediction = float(row["prediction_fraction"])
        accepted = row["accepted"] == "True"
        original_error = float(row["error_pp"])
        if policy == "training_mean":
            pred_mask = None
        else:
            mask_view = rec["decisions"][policy]["mask_view"]
            if mask_view == "low":
                pred_mask = rec["evidence"].low_mask
            elif mask_view == "high":
                pred_mask = rec["evidence"].high_mask
            elif mask_view == "se":
                pred_mask = rec["evidence"].se_mask
            else:
                pred_mask = rec["evidence"].low_mask
        for k_px in PERTURBATIONS:
            pert = perturbed[row["roi"]][k_px]
            ref_frac = float(pert.mean())
            error_pp = 100.0 * abs(prediction - ref_frac)
            if pred_mask is None:
                iou_val = None
            else:
                union = np.count_nonzero(pred_mask | pert)
                iou_val = float(np.count_nonzero(pred_mask & pert) / union) if union else 1.0
            wrong_stop = bool(accepted and error_pp > tolerance_pp)
            per_roi_rows.append(
                {
                    "policy": policy,
                    "roi": row["roi"],
                    "specimen": row["specimen"],
                    "k_px": k_px,
                    "perturbation": _perturbation_label(k_px),
                    "prediction_fraction": prediction,
                    "reference_fraction_baseline": float(row["reference_fraction"]),
                    "reference_fraction_perturbed": ref_frac,
                    "error_pp_baseline": original_error,
                    "error_pp": error_pp,
                    "delta_error_pp_vs_original": error_pp - original_error,
                    "accepted": accepted,
                    "wrong_stop_baseline": row["wrong_stop"] == "True",
                    "wrong_stop": wrong_stop,
                    "tolerance_crossing": bool((error_pp > tolerance_pp) != (original_error > tolerance_pp)),
                    "wrong_stop_status_changed": bool(wrong_stop != (row["wrong_stop"] == "True")),
                    "iou_baseline": float(row["iou"]) if row["iou"] != "" else None,
                    "iou_perturbed": iou_val,
                }
            )

    summary_rows = []
    for policy in FROZEN_POLICIES:
        for k_px in PERTURBATIONS:
            rows = [
                r for r in per_roi_rows
                if r["policy"] == policy and r["k_px"] == k_px
            ]
            agg = aggregate_policy_rows(
                [
                    {
                        "specimen": r["specimen"],
                        "accepted": r["accepted"],
                        "error_pp": r["error_pp"],
                        "iou": r["iou_perturbed"] if policy != "training_mean" else None,
                        "cost_proxy": 0.0,
                    }
                    for r in rows
                ],
                tolerance_pp,
            )
            summary_rows.append(
                {
                    "policy": policy,
                    "k_px": k_px,
                    "perturbation": _perturbation_label(k_px),
                    "n_rois": agg["n_rois"],
                    "n_accepted": agg["n_accepted"],
                    "coverage": agg["coverage"],
                    "mean_reference_fraction": float(np.mean([r["reference_fraction_perturbed"] for r in rows])),
                    "all_region_mae_pp": agg["all_region_mae_pp"],
                    "accepted_mae_pp": agg["accepted_mae_pp"],
                    "all_region_iou": agg["all_region_iou"],
                    "accepted_iou": agg["accepted_iou"],
                    "wrong_stop_fraction_of_all": agg["wrong_stop_fraction_of_all"],
                    "wrong_stop_fraction_of_accepted": agg["wrong_stop_fraction_of_accepted"],
                    "n_wrong_stop_accepted": int(sum(1 for r in rows if r["wrong_stop"])),
                    "n_tolerance_crossings_vs_original": int(sum(1 for r in rows if r["tolerance_crossing"])),
                    "n_wrong_stop_status_changed_vs_original": int(sum(1 for r in rows if r["wrong_stop_status_changed"])),
                    "mean_delta_error_pp_vs_original": float(np.mean([r["delta_error_pp_vs_original"] for r in rows])),
                }
            )

    crossings = [r for r in per_roi_rows if r["tolerance_crossing"]]

    result = {
        "supp_version": SUPP_VERSION,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "assumption_note": (
            "Assumption-based annotation-boundary sensitivity, not corrected truth. "
            "Reference mask eroded/dilated by 8-connected 3x3 element +/-1, +/-2 px; "
            "image border treated as matrix. Frozen predictions, decisions and SE offset unchanged."
        ),
        "units": "fractions [0,1]; errors in pp; IoU unitless; k_px in pixels of the 1024x1024 crop",
        "n_rois": len(evidence_bundle["records"]),
        "n_policies": len(FROZEN_POLICIES),
        "reference_perturbation_rows": ref_rows,
        "per_roi_rows": per_roi_rows,
        "summary_rows": summary_rows,
        "tolerance_crossings": crossings,
    }
    if output_dir is not None:
        out = Path(output_dir)
        write_csv(out / "h_annotation_boundary_reference.csv", ref_rows)
        write_csv(out / "h_annotation_boundary_per_roi.csv", per_roi_rows)
        write_csv(out / "h_annotation_boundary_summary.csv", summary_rows)
        write_csv(out / "h_annotation_boundary_crossings.csv", crossings)
    return result
