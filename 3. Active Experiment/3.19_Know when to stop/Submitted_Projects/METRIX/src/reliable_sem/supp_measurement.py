"""Supplementary (a): measurement checks, specimen bias, calibration and
phase interior/boundary error decomposition.

Label-aware diagnostic evaluation only; never used by any decision rule.
Units: fractions in [0,1]; errors in percentage points (pp) unless stated.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from .supp_common import (
    DEFAULT_TOLERANCE_PP,
    SUPP_VERSION,
    OUTER_EXPOSURE_NOTE,
    write_csv,
    write_json,
)

VIEW_LABELS = (
    ("bse_low", "bse_low", False),
    ("se_low_raw", "se_low", False),
    ("se_low_cal", "se_low", True),
    ("bse_high", "bse_high", False),
    ("se_high_raw", "se_high", False),
    ("se_high_cal", "se_high", True),
    ("fused_low_se", None, False),
    ("fused_high_se", None, False),
)


def _prediction_for_view(record, view_label):
    """Return (prediction_fraction, mask, calibrated_flag, source_view)."""
    ev = record["evidence"]
    offset = record["se_offset"]
    if view_label == "bse_low":
        return ev.low_pred, ev.low_mask, False, "bse_low"
    if view_label == "se_low_raw":
        return ev.se_raw, ev.se_mask, False, "se_low"
    if view_label == "se_low_cal":
        return ev.se_pred, ev.se_mask, True, "se_low"
    if view_label == "bse_high":
        return ev.high_pred, ev.high_mask, False, "bse_high"
    if view_label == "se_high_raw":
        raw = record["view_raw"]["se_high"]
        return raw, record["view_masks"]["se_high"], False, "se_high"
    if view_label == "se_high_cal":
        raw = record["view_raw"]["se_high"]
        return float(np.clip(raw + offset, 0.0, 1.0)), record["view_masks"]["se_high"], True, "se_high"
    if view_label == "fused_low_se":
        return ev.fused_low_se, ev.low_mask, True, "bse_low+se_low"
    if view_label == "fused_high_se":
        return ev.fused_high_se, ev.high_mask, True, "bse_high+se_low"
    raise ValueError(view_label)


def per_view_error_table(evidence_bundle, tolerance_pp=DEFAULT_TOLERANCE_PP):
    rows = []
    for rec in evidence_bundle["records"]:
        ref = rec["truth_fraction"]
        truth = rec["truth"]
        for view_label in [v[0] for v in VIEW_LABELS]:
            pred, mask, calibrated, source = _prediction_for_view(rec, view_label)
            err = 100.0 * abs(pred - ref)
            union = np.count_nonzero(mask | truth)
            iou_val = float(np.count_nonzero(mask & truth) / union) if union else 1.0
            dwell = rec["view_dwell"].get(source) if source in rec["view_dwell"] else None
            cost = rec["view_cost"].get(source) if source in rec["view_cost"] else None
            rows.append(
                {
                    "roi": rec["roi"],
                    "specimen": rec["specimen"],
                    "held_out_specimen": rec["held_out_specimen"],
                    "view_label": view_label,
                    "source_view": source,
                    "calibrated": calibrated,
                    "prediction_fraction": float(pred),
                    "reference_fraction": float(ref),
                    "signed_error_pp": 100.0 * (pred - ref),
                    "abs_error_pp": err,
                    "iou": iou_val,
                    "within_5pp": bool(err <= tolerance_pp),
                    "dwell_s": dwell if dwell is not None else "",
                    "cost_proxy": cost if cost is not None else "",
                    "se_offset_fold": rec["se_offset"] if calibrated else "",
                }
            )
    return rows


def specimen_bias_table(view_rows):
    rows = []
    for specimen in sorted({r["specimen"] for r in view_rows}):
        for view_label, _, _ in VIEW_LABELS:
            group = [
                r for r in view_rows
                if r["specimen"] == specimen and r["view_label"] == view_label
            ]
            if not group:
                continue
            signed = np.asarray([r["signed_error_pp"] for r in group], dtype=float)
            rows.append(
                {
                    "specimen": specimen,
                    "view_label": view_label,
                    "n_rois": len(group),
                    "mean_prediction_fraction": float(np.mean([r["prediction_fraction"] for r in group])),
                    "mean_reference_fraction": float(np.mean([r["reference_fraction"] for r in group])),
                    "mean_signed_error_pp": float(signed.mean()),
                    "sd_signed_error_pp": float(signed.std(ddof=1)) if len(group) > 1 else 0.0,
                    "mae_pp": float(np.mean([r["abs_error_pp"] for r in group])),
                    "max_abs_error_pp": float(np.max([r["abs_error_pp"] for r in group])),
                    "n_over_5pp": int(sum(1 for r in group if r["abs_error_pp"] > 5.0)),
                    "mean_iou": float(np.mean([r["iou"] for r in group])),
                }
            )
    return rows


def calibration_diagnostics(evidence_bundle, view_rows):
    """SE additive-offset diagnostics: pooled vs per-specimen bias, and the
    offset estimation uncertainty from specimen-held-out cross-fitted training
    residuals (recomputed with training-only labels)."""
    from .core import Dataset
    from .v1 import NormalizedStore, fit_base
    from .v1_final import VIEWS

    data_dir = evidence_bundle["data_dir"]
    dataset = Dataset(data_dir)
    store = NormalizedStore(dataset)

    per_fold = []
    for held_out, outer_train, outer_test in dataset.folds():
        allowed = {r["roi"] for r in outer_train}
        real_label = dataset.label

        def guarded(roi, allowed=allowed, loader=real_label):
            if roi not in allowed:
                raise AssertionError(f"Outer-test label access attempted: {roi}")
            return loader(roi)

        train_specimens = sorted({r["specimen"] for r in outer_train})
        residuals = []
        residual_rows = []
        for held_in in train_specimens:
            inner_train = [r for r in outer_train if r["specimen"] != held_in]
            inner_eval = [r for r in outer_train if r["specimen"] == held_in]
            base = fit_base(inner_train, store, guarded, "otsu")
            for region in inner_eval:
                roi = region["roi"]
                raw = float(base.predict_mask(store(roi, "se_low"), "se_low").mean())
                truth = float(np.asarray(guarded(roi), dtype=bool).mean())
                residual = 100.0 * (truth - raw)
                residuals.append(residual)
                residual_rows.append(
                    {
                        "training_specimen": held_in,
                        "roi": roi,
                        "raw_se_fraction": raw,
                        "training_reference_fraction": truth,
                        "residual_reference_minus_raw_pp": residual,
                    }
                )
        residuals = np.asarray(residuals, dtype=float)
        n = len(residuals)
        offset_pp = float(residuals.mean())
        sd = float(residuals.std(ddof=1)) if n > 1 else 0.0
        se_mean = sd / np.sqrt(n) if n > 0 else None
        per_fold.append(
            {
                "outer_fold_held_out": held_out,
                "offset_pp_recomputed": offset_pp,
                "offset_pp_frozen": next(
                    f["se_offset"] for f in evidence_bundle["folds_meta"]
                    if f["outer_fold_held_out"] == held_out
                ) * 100.0,
                "n_training_crossfit_records": n,
                "residual_sd_pp": sd,
                "offset_se_pp": float(se_mean) if se_mean is not None else None,
                "offset_ci95_normal_approx_pp": [
                    float(offset_pp - 1.96 * se_mean),
                    float(offset_pp + 1.96 * se_mean),
                ] if se_mean is not None else None,
                "residuals_by_training_specimen_mean_pp": {
                    spec: float(np.mean([r["residual_reference_minus_raw_pp"] for r in residual_rows if r["training_specimen"] == spec]))
                    for spec in train_specimens
                },
                "training_records": residual_rows,
            }
        )

    def pooled_mean(view_label):
        return float(np.mean([r["signed_error_pp"] for r in view_rows if r["view_label"] == view_label]))

    se_specimen = {}
    for specimen in sorted({r["specimen"] for r in view_rows}):
        se_specimen[specimen] = {
            label: float(np.mean([
                r["signed_error_pp"] for r in view_rows
                if r["view_label"] == label and r["specimen"] == specimen
            ]))
            for label in ("se_low_raw", "se_low_cal", "bse_low", "bse_high")
        }
    raw_spec_absmax = max(abs(v["se_low_raw"]) for v in se_specimen.values())
    cal_spec_absmax = max(abs(v["se_low_cal"]) for v in se_specimen.values())
    return {
        "supp_version": SUPP_VERSION,
        "units": "percentage points (pp) vs reference magenta fraction; n=12 outer ROIs; 8 cross-fitted training ROIs per outer fold",
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "per_fold_offset_estimation": per_fold,
        "pooled_mean_signed_se_low_raw_pp": pooled_mean("se_low_raw"),
        "pooled_mean_signed_se_low_calibrated_pp": pooled_mean("se_low_cal"),
        "pooled_mean_signed_bse_low_pp": pooled_mean("bse_low"),
        "pooled_mean_signed_bse_high_pp": pooled_mean("bse_high"),
        "per_specimen_mean_signed_error_pp": se_specimen,
        "max_abs_specimen_mean_signed_se_low_raw_pp": float(raw_spec_absmax),
        "max_abs_specimen_mean_signed_se_low_calibrated_pp": float(cal_spec_absmax),
        "interpretation": (
            "The single additive SE offset removes the pooled average SE over-estimate "
            "across the 12 outer ROIs, but it cannot remove specimen-specific bias: "
            "specimen mean signed SE error after calibration still spans a wide range "
            "(see per_specimen_mean_signed_error_pp). Q980_9h_AC remains over-estimated by both detectors."
        ),
    }


def deform_structure():
    return np.ones((3, 3), dtype=bool)


def boundary_decomposition(evidence_bundle, band_px=2, tolerance_pp=DEFAULT_TOLERANCE_PP):
    """Decompose segmentation errors into interior / boundary-band / exterior.

    Reference mask R.  With 8-connected 3x3 structuring element and ``band_px``
    iterations:
      interior = erode(R, k)                  (confident carbide interior)
      dilated  = dilate(R, k)                 (R plus exterior rim)
      band     = dilated & ~interior          (within k px of reference edge)
      exterior = ~dilated                     (confident matrix)

    Every XOR pixel is exactly one of:
      interior false negative (carbide missed in eroded reference),
      exterior false positive (carbide claimed far outside reference),
      boundary-band error (either direction within the k-px band).
    Also reports each component's signed contribution to the area-fraction
    error (pp).  Assumption: the reference mask defines the boundary location;
    the band is a diagnostic partition, not corrected truth.
    """
    structure = deform_structure()
    k = int(band_px)
    roi_rows = []
    for rec in evidence_bundle["records"]:
        truth = rec["truth"]
        n_px = truth.size
        ref_px = int(truth.sum())
        interior = binary_erosion(truth, structure=structure, iterations=k, border_value=0)
        dilated = binary_dilation(truth, structure=structure, iterations=k, border_value=0)
        band = dilated & ~interior
        exterior = ~dilated
        band_px_count = int(band.sum())
        base = {
            "roi": rec["roi"],
            "specimen": rec["specimen"],
            "band_px": k,
            "image_px": n_px,
            "reference_px": ref_px,
            "reference_fraction": float(truth.mean()),
            "interior_px": int(interior.sum()),
            "boundary_band_px": band_px_count,
            "exterior_px": int(exterior.sum()),
            "boundary_band_share_of_image": band_px_count / n_px,
            "boundary_band_share_of_reference": band_px_count / ref_px if ref_px else None,
        }
        for view in ("bse_low", "se_low", "bse_high", "se_high"):
            pred = rec["view_masks"][view]
            pred_px = int(pred.sum())
            xor = pred ^ truth
            fn_interior = (~pred) & truth & interior
            fp_exterior = pred & (~truth) & exterior
            band_err = xor & band
            fp_band = pred & (~truth) & band
            fn_band = (~pred) & truth & band
            # sanity: partition must be exact and complete
            assert int(fn_interior.sum()) + int(fp_exterior.sum()) + int(band_err.sum()) == int(xor.sum())
            assert int((fp_band.sum()) + (fn_band.sum())) == int(band_err.sum())
            total_err = int(xor.sum())
            signed_px = pred_px - ref_px
            assert signed_px == (
                -int(fn_interior.sum()) + int(fp_exterior.sum()) + int(fp_band.sum()) - int(fn_band.sum())
            )
            row = dict(base)
            row.update(
                {
                    "view": view,
                    "prediction_fraction": pred_px / n_px,
                    "signed_error_pp": 100.0 * signed_px / n_px,
                    "abs_error_pp": 100.0 * abs(signed_px) / n_px,
                    "iou": float(np.count_nonzero(pred & truth) / max(np.count_nonzero(pred | truth), 1)),
                    "xor_error_px": total_err,
                    "fp_total_px": int((pred & (~truth)).sum()),
                    "fn_total_px": int(((~pred) & truth).sum()),
                    "interior_fn_px": int(fn_interior.sum()),
                    "exterior_fp_px": int(fp_exterior.sum()),
                    "boundary_band_fp_px": int(fp_band.sum()),
                    "boundary_band_fn_px": int(fn_band.sum()),
                    "boundary_band_error_px": int(band_err.sum()),
                    "share_boundary_band_of_error": (int(band_err.sum()) / total_err) if total_err else None,
                    "share_interior_fn_of_error": (int(fn_interior.sum()) / total_err) if total_err else None,
                    "share_exterior_fp_of_error": (int(fp_exterior.sum()) / total_err) if total_err else None,
                    "signed_contribution_boundary_band_pp": 100.0 * (int(fp_band.sum()) - int(fn_band.sum())) / n_px,
                    "signed_contribution_interior_fn_pp": -100.0 * int(fn_interior.sum()) / n_px,
                    "signed_contribution_exterior_fp_pp": 100.0 * int(fp_exterior.sum()) / n_px,
                    "within_5pp": bool(100.0 * abs(signed_px) / n_px <= tolerance_pp),
                }
            )
            roi_rows.append(row)

    summary_rows = []
    for view in ("bse_low", "se_low", "bse_high", "se_high"):
        group = [r for r in roi_rows if r["view"] == view]
        by_spec = []
        for specimen in sorted({r["specimen"] for r in group}):
            sg = [r for r in group if r["specimen"] == specimen]
            def _m(key):
                vals = [r[key] for r in sg if r[key] is not None]
                return float(np.mean(vals)) if vals else None
            by_spec.append(
                {
                    "share_boundary_band_of_error": _m("share_boundary_band_of_error"),
                    "share_interior_fn_of_error": _m("share_interior_fn_of_error"),
                    "share_exterior_fp_of_error": _m("share_exterior_fp_of_error"),
                }
            )
        def _mean_or_none(vals):
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else None

        summary_rows.append(
            {
                "view": view,
                "band_px": k,
                "n_rois": len(group),
                "mean_abs_error_pp": float(np.mean([r["abs_error_pp"] for r in group])),
                "mean_signed_error_pp": float(np.mean([r["signed_error_pp"] for r in group])),
                "mean_xor_error_px": float(np.mean([r["xor_error_px"] for r in group])),
                "mean_interior_fn_px": float(np.mean([r["interior_fn_px"] for r in group])),
                "mean_exterior_fp_px": float(np.mean([r["exterior_fp_px"] for r in group])),
                "mean_boundary_band_error_px": float(np.mean([r["boundary_band_error_px"] for r in group])),
                "macro_share_boundary_band_of_error": _mean_or_none([s["share_boundary_band_of_error"] for s in by_spec]),
                "macro_share_interior_fn_of_error": _mean_or_none([s["share_interior_fn_of_error"] for s in by_spec]),
                "macro_share_exterior_fp_of_error": _mean_or_none([s["share_exterior_fp_of_error"] for s in by_spec]),
                "mean_signed_contribution_boundary_band_pp": float(np.mean([r["signed_contribution_boundary_band_pp"] for r in group])),
                "mean_signed_contribution_interior_fn_pp": float(np.mean([r["signed_contribution_interior_fn_pp"] for r in group])),
                "mean_signed_contribution_exterior_fp_pp": float(np.mean([r["signed_contribution_exterior_fp_pp"] for r in group])),
                "mean_boundary_band_share_of_image": float(np.mean([r["boundary_band_share_of_image"] for r in group])),
            }
        )
    return roi_rows, summary_rows


def threshold_sensitivity_table(evidence_bundle):
    rows = []
    for rec in evidence_bundle["records"]:
        for view in ("bse_low", "se_low", "bse_high", "se_high"):
            th = rec["threshold_sens"][view]
            f_minus = th["minus_0.02"]["fraction"]
            f_otsu = th["otsu"]["fraction"]
            f_plus = th["plus_0.02"]["fraction"]
            rows.append(
                {
                    "roi": rec["roi"],
                    "specimen": rec["specimen"],
                    "view": view,
                    "otsu_threshold_normalized": th["otsu"]["threshold"],
                    "fraction_threshold_minus_0.02": f_minus,
                    "fraction_otsu": f_otsu,
                    "fraction_threshold_plus_0.02": f_plus,
                    "fraction_spread_pp": 100.0 * abs(f_plus - f_minus),
                    "reference_fraction": rec["truth_fraction"],
                }
            )
    summary = []
    for view in ("bse_low", "se_low", "bse_high", "se_high"):
        group = [r for r in rows if r["view"] == view]
        summary.append(
            {
                "view": view,
                "n_rois": len(group),
                "mean_fraction_spread_pp": float(np.mean([r["fraction_spread_pp"] for r in group])),
                "max_fraction_spread_pp": float(np.max([r["fraction_spread_pp"] for r in group])),
                "mean_abs_fraction_spread_pp": float(np.mean([abs(r["fraction_threshold_plus_0.02"] - r["fraction_threshold_minus_0.02"]) * 100 for r in group])),
            }
        )
    return rows, summary


def run_measurement_analysis(evidence_bundle, output_dir=None):
    view_rows = per_view_error_table(evidence_bundle)
    bias_rows = specimen_bias_table(view_rows)
    calib = calibration_diagnostics(evidence_bundle, view_rows)
    decomp_roi, decomp_summary = boundary_decomposition(evidence_bundle, band_px=2)
    thresh_rows, thresh_summary = threshold_sensitivity_table(evidence_bundle)

    # Robust measurement checks: view spread per ROI, mask/fraction identities.
    spread_rows = []
    for rec in evidence_bundle["records"]:
        ev = rec["evidence"]
        raw_views = [ev.low_pred, ev.se_raw, ev.high_pred, rec["view_raw"]["se_high"]]
        spread_rows.append(
            {
                "roi": rec["roi"],
                "specimen": rec["specimen"],
                "reference_fraction": rec["truth_fraction"],
                "raw_view_min_fraction": float(min(raw_views)),
                "raw_view_max_fraction": float(max(raw_views)),
                "raw_view_range_pp": 100.0 * (max(raw_views) - min(raw_views)),
                "raw_view_sd_pp": float(np.std(raw_views, ddof=1) * 100.0),
                "mask_mean_equals_fraction": bool(
                    abs(rec["view_masks"]["bse_low"].mean() - ev.low_pred) < 1e-12
                    and abs(rec["view_masks"]["se_low"].mean() - ev.se_raw) < 1e-12
                    and abs(rec["view_masks"]["bse_high"].mean() - ev.high_pred) < 1e-12
                ),
                "mask_shape": "x".join(str(s) for s in rec["view_masks"]["bse_low"].shape),
            }
        )

    result = {
        "supp_version": SUPP_VERSION,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "units": "fractions [0,1]; errors in percentage points (pp); IoU unitless [0,1]; band in pixels of the 1024x1024 crop",
        "n_rois": len(evidence_bundle["records"]),
        "n_specimens": len({r["specimen"] for r in evidence_bundle["records"]}),
        "view_error_rows": view_rows,
        "specimen_bias_rows": bias_rows,
        "calibration_diagnostics": calib,
        "boundary_decomposition_roi": decomp_roi,
        "boundary_decomposition_summary": decomp_summary,
        "threshold_sensitivity_rows": thresh_rows,
        "threshold_sensitivity_summary": thresh_summary,
        "view_spread_rows": spread_rows,
    }
    if output_dir is not None:
        out = Path(output_dir)
        write_csv(out / "a_view_errors.csv", view_rows)
        write_csv(out / "a_specimen_bias.csv", bias_rows)
        write_csv(out / "a_region_error_decomposition.csv", decomp_roi)
        write_csv(out / "a_error_decomposition_summary.csv", decomp_summary)
        write_csv(out / "a_threshold_sensitivity.csv", thresh_rows)
        write_csv(out / "a_threshold_sensitivity_summary.csv", thresh_summary)
        write_csv(out / "a_view_spread.csv", spread_rows)
        write_json(out / "a_calibration_diagnostics.json", calib)
    return result
