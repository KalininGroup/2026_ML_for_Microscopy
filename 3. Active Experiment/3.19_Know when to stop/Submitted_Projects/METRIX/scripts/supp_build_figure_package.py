"""Build the canonical METRIX Figure Source Package + ZIP (Session 01, 3.19).

Contents: raw numerical results (frozen + supplementary, full precision),
plot-ready CSV per figure/panel, real SEM crops and derived image panels
(reference/predicted masks, segmentation labels, disagreement maps, boundary
maps, text-free per-ROI strips), original figures, plot-generation scripts,
FIGURE-MANIFEST.csv, DATA-DICTIONARY.md and README.md.

Reads frozen results/v1_outer and results/v1_inner read-only.  Re-derives
masks from frozen fold models with training-only guards (asserts equality with
frozen rows) to export predicted masks; never modifies frozen results.
"""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from reliable_sem import supp_common
from reliable_sem.core import Dataset
from reliable_sem.supp_measurement import deform_structure
from scipy.ndimage import binary_dilation, binary_erosion

VERSION = "METRIX-figure-source-package-1.0"
DISCLOSURE = (
    "Supplementary/post-hoc and retrospective: outer predictions/labels were exposed by an earlier "
    "evaluator-only diagnostic (scripts/diagnose_views.py) before the design was frozen on training-only "
    "inner validation; the frozen outer evaluation was then run once. METRIX v1 frozen results remain "
    "immutable; Standard Starter data only (3 specimens, 12 ROIs, 48 starter images, 1024x1024 crops); "
    "Extended Dataset HOLD / CONDITIONAL GO, not used."
)
VIEWS = ("bse_low", "se_low", "bse_high", "se_high")


def _read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path, rows, fieldnames=None):
    return supp_common.write_csv(path, rows, fieldnames=fieldnames)


def _save_gray(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.asarray(arr) * 255).astype(np.uint8), mode="L").save(path, optimize=True)


def _save_rgb(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").save(path, optimize=True)


def segmentation_label_rgb(pred, truth):
    rgb = np.zeros(pred.shape + (3,), dtype=np.uint8)
    rgb[...] = (40, 40, 40)          # TN background/matrix
    rgb[truth & pred] = (0, 200, 80)  # TP carbide
    rgb[(~truth) & pred] = (230, 60, 50)  # FP
    rgb[truth & (~pred)] = (60, 120, 235)  # FN
    return rgb


def boundary_map_rgb(truth, band_px=2):
    structure = deform_structure()
    interior = binary_erosion(truth, structure=structure, iterations=band_px, border_value=0)
    dilated = binary_dilation(truth, structure=structure, iterations=band_px, border_value=0)
    band = dilated & ~interior
    rgb = np.zeros(truth.shape + (3,), dtype=np.uint8)
    rgb[...] = (30, 30, 30)
    rgb[interior] = (255, 0, 255)
    rgb[band] = (255, 220, 0)
    return rgb


def build_plot_data(root: Path, pkg: Path, bundle):
    outer = root / "results" / "v1_outer"
    supp = root / "results" / "supplementary"
    inner = root / "results" / "v1_inner"
    pd_dir = pkg / "plot_data"
    pd_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((outer / "summary.json").read_text(encoding="utf-8"))
    policies = {r["policy"]: r for r in _read_csv(outer / "policies_summary.csv")}
    sweep = _read_csv(outer / "budget_sweep.csv")
    frozen_rows = _read_csv(outer / "rows.csv")
    always_high = float(policies["METRIX_fixed_high"]["total_cost_proxy_all_rois"])

    main_names = [
        "training_mean", "METRIX_fixed_low", "METRIX_fixed_high", "METRIX_se_calibrated",
        "METRIX_pair", "METRIX_high_pair", "METRIX_adaptive",
    ]
    main_rows = []
    for name in main_names:
        p = policies[name]
        main_rows.append(
            {
                "policy": name,
                "n_rois": p["n_rois"], "n_accepted": p["n_accepted"],
                "coverage": p["coverage"], "accepted_mae_pp": p["mae_pp"],
                "accepted_iou": p["iou"],
                "wrong_stop_fraction_of_all": p["wrong_stop_fraction_of_all"],
                "wrong_stop_fraction_of_accepted": p["wrong_stop_fraction_of_accepted"],
                "total_cost_proxy": p["total_cost_proxy_all_rois"],
                "cost_pct_of_always_high": 100.0 * float(p["total_cost_proxy_all_rois"]) / always_high,
            }
        )
    _write_csv(pd_dir / "fig_error_cost_coverage__main_policies.csv", main_rows)

    at = [{"threshold_T": r["setting"], **{k: r[k] for k in r if k != "kind" and k != "seed"}}
          for r in sweep if r["kind"] == "adaptive_threshold"]
    _write_csv(pd_dir / "fig_error_cost_coverage__threshold_curve.csv", at)
    _write_csv(pd_dir / "fig_risk_coverage__threshold_curve.csv", at)

    rb = [r for r in sweep if r["kind"] == "random_budget"]
    rb_k = []
    for k in sorted({int(r["setting"]) for r in rb}):
        group = [r for r in rb if int(r["setting"]) == k]
        rb_k.append(
            {
                "k_escalated_per_fold": k,
                "n_seeds": len(group),
                "mean_total_cost_proxy": float(np.mean([float(r["total_cost_proxy_all_rois"]) for r in group])),
                "mean_macro_mae_pp": float(np.mean([float(r["macro_mae_pp"]) for r in group])),
                "sd_macro_mae_pp": float(np.std([float(r["macro_mae_pp"]) for r in group], ddof=1)) if len(group) > 1 else None,
                "mean_wrong_stop_all": float(np.mean([float(r["wrong_stop_all"]) for r in group])),
                "mean_escalated_rois": float(np.mean([float(r["escalated_rois"]) for r in group])),
            }
        )
    _write_csv(pd_dir / "fig_error_cost_coverage__random_budget_curve.csv", rb)
    _write_csv(pd_dir / "fig_error_cost_coverage__random_budget_k_summary.csv", rb_k)

    eq = []
    for metric, d in summary["random_equal_cost_seed_summary"].items():
        eq.append({"metric": metric, **d})
    _write_csv(pd_dir / "fig_error_cost_coverage__random_equal_cost_summary.csv", eq)

    starter_path = root / "results" / "public_otsu" / "summary.json"
    if starter_path.exists():
        st = json.loads(starter_path.read_text(encoding="utf-8"))["policies"]
        rows = []
        for name in sorted(st):
            s = st[name]
            rows.append(
                {
                    "policy": name, "coverage": s.get("coverage"), "mae_pp": s.get("mae_pp"),
                    "iou": s.get("iou"), "wrong_stop_fraction_of_all": s.get("wrong_stop_fraction_of_all"),
                    "wrong_stop_fraction_of_accepted": s.get("wrong_stop_fraction_of_accepted"),
                    "cost_proxy_per_roi": s.get("cost_proxy"), "cost_proxy_x12": float(s.get("cost_proxy", 0)) * 12,
                }
            )
        _write_csv(pd_dir / "fig_error_cost_coverage__starter_controls.csv", rows)

    adaptive_rows = [r for r in frozen_rows if r["policy"] == "METRIX_adaptive"]
    trace_cols = [
        "roi", "specimen", "prediction_fraction", "reference_fraction", "error_pp", "iou",
        "accepted", "wrong_stop", "reason", "requested", "cost_proxy", "risk_at_stop_pp",
        "reliability_score", "stop_stage", "low_pred", "se_raw", "se_pred", "high_pred",
        "fused_low_se", "fused_high_se", "mask_iou_low_se", "mask_risk_low_se",
        "mask_iou_high_se", "mask_risk_high_se",
    ]
    dt = [{k: r[k] for k in trace_cols} for r in adaptive_rows]
    _write_csv(pd_dir / "fig_decision_trace__per_roi.csv", dt)
    _write_csv(pd_dir / "fig_decision_trace_examples__adaptive_rows.csv", dt)
    # threshold sensitivity per-ROI rows for risk-coverage panel
    sens = _read_csv(outer / "threshold_sensitivity_rows.csv")
    _write_csv(
        pd_dir / "fig_risk_coverage__per_roi_by_threshold.csv",
        [{k: r[k] for k in ("policy", "roi", "specimen", "prediction_fraction", "reference_fraction", "error_pp", "accepted", "error_pp", "cost_proxy", "decision_threshold") if k in r} for r in sens],
    )

    # per-specimen metrics for frozen policies from supplementary table
    per_spec = _read_csv(supp / "d_policy_per_specimen.csv")
    _write_csv(pd_dir / "fig_per_specimen__per_specimen_metrics.csv", per_spec)

    # supplementary figure plot data
    shutil.copyfile(supp / "d_policy_comparison.csv", pd_dir / "supp_policy_comparison__macro.csv")
    shutil.copyfile(supp / "d_policy_per_roi.csv", pd_dir / "supp_policy_comparison__per_roi.csv")
    shutil.copyfile(supp / "e_matched_cost_coverage_144.csv", pd_dir / "supp_matched_controls__cost_coverage_144.csv")
    shutil.copyfile(supp / "e_matched_cost_single_escalation.csv", pd_dir / "supp_matched_controls__single_escalation_12.csv")
    shutil.copyfile(supp / "e_matched_coverage_pair_12.csv", pd_dir / "supp_matched_controls__pair_coverage_12.csv")
    shutil.copyfile(supp / "a_error_decomposition_summary.csv", pd_dir / "supp_boundary_decomposition__summary.csv")
    shutil.copyfile(supp / "a_region_error_decomposition.csv", pd_dir / "supp_boundary_decomposition__per_roi.csv")
    shutil.copyfile(supp / "b_reliability_roi_table.csv", pd_dir / "supp_reliability__roi_table.csv")
    shutil.copyfile(supp / "b_reliability_associations.csv", pd_dir / "supp_reliability__associations.csv")
    shutil.copyfile(supp / "h_annotation_boundary_summary.csv", pd_dir / "supp_annotation_boundary__summary.csv")
    shutil.copyfile(supp / "h_annotation_boundary_per_roi.csv", pd_dir / "supp_annotation_boundary__per_roi.csv")
    shutil.copyfile(supp / "c_per_roi_view_effects.csv", pd_dir / "supp_view_effects__per_roi.csv")
    shutil.copyfile(supp / "h_loso_jackknife.csv", pd_dir / "supp_specimen_jackknife.csv")
    shutil.copyfile(supp / "b_fraction_level_bins.csv", pd_dir / "supp_reliability__fraction_level_bins.csv")

    # Joined full-precision per-ROI evidence table (one row per ROI)
    rel = {r["roi"]: r for r in _read_csv(supp / "b_reliability_roi_table.csv")}
    ve = {r["roi"]: r for r in _read_csv(supp / "c_per_roi_view_effects.csv")}
    merged = []
    for rec in bundle["records"]:
        roi = rec["roi"]
        r = rel[roi]
        v = ve[roi]
        row = {
            "roi": roi, "specimen": rec["specimen"], "held_out_specimen": rec["held_out_specimen"],
            "fold_id": rec["fold_id"], "se_offset_fraction": rec["se_offset"],
            "se_offset_pp": 100.0 * rec["se_offset"],
            "reference_fraction": rec["truth_fraction"],
        }
        for view in VIEWS:
            row[f"{view}_predicted_fraction"] = rec["view_raw"][view]
            row[f"{view}_dwell_s"] = rec["view_dwell"][view]
            row[f"{view}_cost_proxy"] = rec["view_cost"][view]
        row.update(
            {
                "se_low_calibrated_fraction": rec["evidence"].se_pred,
                "se_high_calibrated_exploratory_fraction": float(np.clip(rec["view_raw"]["se_high"] + rec["se_offset"], 0.0, 1.0)),
                "fused_low_se_fraction": rec["evidence"].fused_low_se,
                "fused_high_se_fraction": rec["evidence"].fused_high_se,
                "adaptive_reported_fraction": r["adaptive_reported_fraction"],
                "adaptive_accepted": r["adaptive_accepted"],
                "adaptive_error_pp": r["error_adaptive_final_pp"],
                "D_low": r["D_low"], "D_high": r["D_high"],
                "iou_low_se_masks": r["iou_low_se_masks"], "iou_high_se_masks": r["iou_high_se_masks"],
                "signed_bias_bse_low_pp": v["bse_low_signed_error_pp"],
                "signed_bias_se_low_raw_pp": v["se_low_raw_signed_error_pp"],
                "signed_bias_se_low_cal_pp": v["se_low_cal_signed_error_pp"],
                "signed_bias_bse_high_pp": v["bse_high_signed_error_pp"],
                "signed_bias_se_high_raw_pp": v["se_high_raw_signed_error_pp"],
                "signed_bias_se_high_cal_exploratory_pp": v["se_high_cal_signed_error_pp"],
                "abs_error_bse_low_pp": v["bse_low_abs_error_pp"],
                "abs_error_se_low_raw_pp": v["se_low_raw_abs_error_pp"],
                "abs_error_se_low_cal_pp": v["se_low_cal_abs_error_pp"],
                "abs_error_bse_high_pp": v["bse_high_abs_error_pp"],
                "abs_error_se_high_raw_pp": v["se_high_raw_abs_error_pp"],
                "abs_error_se_high_cal_exploratory_pp": v["se_high_cal_abs_error_pp"],
                "abs_error_fused_low_se_pp": v["fused_low_se_abs_error_pp"],
                "abs_error_fused_high_se_pp": v["fused_high_se_abs_error_pp"],
                "iou_bse_low": v["bse_low_iou"], "iou_se_low": v["se_low_raw_iou"],
                "iou_bse_high": v["bse_high_iou"], "iou_se_high": v["se_high_raw_iou"],
            }
        )
        merged.append(row)
    _write_csv(pd_dir / "per_roi_evidence_table.csv", merged)
    return merged


def export_images(root: Path, pkg: Path, bundle):
    data = Dataset(root / "data" / "processed")
    img_dir = pkg / "images"
    counts = {"sem_crops": 0, "reference_masks": 0, "predicted_masks": 0, "segmentation_labels": 0, "disagreement_maps": 0, "boundary_evidence": 0, "per_roi_strips": 0}
    for rec in bundle["records"]:
        roi = rec["roi"]
        truth = rec["truth"]
        ref_path = img_dir / "reference_masks" / f"{roi}__reference_mask.png"
        _save_gray(ref_path, truth)
        counts["reference_masks"] += 1
        band_rgb = boundary_map_rgb(truth, band_px=2)
        _save_rgb(img_dir / "boundary_evidence" / f"{roi}__reference_boundary_map_pm2px.png", band_rgb)
        counts["boundary_evidence"] += 1
        strip_panels = []
        for view in VIEWS:
            raw_img = np.asarray(data.image(roi, view))
            if raw_img.dtype != np.uint8:
                raw_img = np.clip(raw_img, 0, 255).astype(np.uint8)
            crop_path = img_dir / "sem_crops" / f"{roi}__{view}.png"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(raw_img, mode="L").save(crop_path, optimize=True)
            counts["sem_crops"] += 1
            strip_panels.append(np.asarray(Image.fromarray(raw_img, mode="L").resize((384, 384))))
            pred = rec["view_masks"][view]
            _save_gray(img_dir / "predicted_masks" / f"{roi}__{view}__predicted_mask.png", pred)
            counts["predicted_masks"] += 1
            _save_rgb(img_dir / "segmentation_labels" / f"{roi}__{view}__segmentation_labels.png", segmentation_label_rgb(pred, truth))
            counts["segmentation_labels"] += 1
        # disagreement maps
        for name, other in (("bse_low", "se_low"), ("bse_high", "se_low")):
            xor = np.logical_xor(rec["view_masks"][name], rec["view_masks"][other])
            _save_gray(img_dir / "disagreement_maps" / f"{roi}__{name}_vs_{other}__xor.png", xor)
            counts["disagreement_maps"] += 1
        # text-free per-ROI strip: 4 raw views, reference, 4 predicted masks, 2 xor maps, boundary map (12 panels)
        panels = list(strip_panels)
        panels.append(np.asarray(Image.fromarray((truth * 255).astype(np.uint8), mode="L").resize((384, 384))))
        for view in VIEWS:
            panels.append(np.asarray(Image.fromarray((rec["view_masks"][view] * 255).astype(np.uint8), mode="L").resize((384, 384))))
        for name, other in (("bse_low", "se_low"), ("bse_high", "se_low")):
            xor = np.logical_xor(rec["view_masks"][name], rec["view_masks"][other])
            panels.append(np.asarray(Image.fromarray((xor * 255).astype(np.uint8), mode="L").resize((384, 384))))
        band_gray = np.full(truth.shape, 20, dtype=np.uint8)
        band_gray[band_rgb[..., 1] == 220] = 255
        band_gray[band_rgb[..., 0] == 255] = 180
        panels.append(np.asarray(Image.fromarray(band_gray, mode="L").resize((384, 384))))
        strip = np.concatenate(panels, axis=1)
        strip_path = img_dir / "per_roi_strips" / f"{roi}__panel_strip_no_text.png"
        strip_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(strip, mode=None).save(strip_path, optimize=True)
        counts["per_roi_strips"] += 1
    return counts


def build_manifest(root: Path, pkg: Path, bundle, image_counts, extra_files):
    rows = []

    def add(figure_or_panel, file, source_script, source_columns, units, formula, aggregation, sample_counts, exclusions, version, notes=""):
        rows.append(
            {
                "figure_or_panel": figure_or_panel, "file": file, "source_script": source_script,
                "source_columns": source_columns, "units": units, "formula_or_normalization": formula,
                "aggregation": aggregation, "sample_counts": sample_counts, "exclusions": exclusions,
                "experiment_version": version, "notes": notes,
            }
        )

    frozen_fig_scripts = {
        "error_cost_coverage.png": "scripts/plot_v1_results.py",
        "decision_trace.png": "scripts/plot_v1_results.py",
        "segmentation_overlays.png": "scripts/plot_v1_scientific.py",
        "risk_coverage.png": "scripts/plot_v1_scientific.py",
        "per_specimen_performance.png": "scripts/plot_v1_scientific.py",
        "decision_trace_examples.png": "scripts/plot_v1_scientific.py",
    }
    for name, script in frozen_fig_scripts.items():
        add(
            f"original frozen figure: {name}", f"originals/frozen_v1_outer_figures/{name}", script,
            "raw/frozen_v1_outer/{policies_summary,budget_sweep,rows,threshold_sensitivity_rows}.csv; summary.json; results/public_otsu/summary.json; data/processed images/labels (for overlays)",
            "pp (MAE), fraction (coverage), unitless (IoU), cost proxy units",
            "frozen tables plotted directly; overlays use real 1024x1024 crops and frozen fold-model masks",
            "specimen macro-average for MAE/coverage/wrong-stop; total cost summed over 12 ROIs",
            "3 specimens, 12 ROIs, 48 starter views, 4 views/ROI", "none",
            "METRIX-v1-frozen (commit 07f8d9d)", "canonical frozen figure copied byte-identical; not modified",
        )
    supp_figs = {
        "error_cost_coverage_v2.png": "plot_data/fig_error_cost_coverage__main_policies.csv + __threshold_curve.csv + __random_budget_curve.csv + __random_equal_cost_summary.csv + __starter_controls.csv",
        "supp_policy_comparison.png": "plot_data/supp_policy_comparison__macro.csv",
        "supp_matched_controls.png": "plot_data/supp_matched_controls__cost_coverage_144.csv + __single_escalation_12.csv + raw/supplementary/supp_summary.json",
        "supp_boundary_decomposition.png": "plot_data/supp_boundary_decomposition__summary.csv",
        "supp_reliability.png": "plot_data/supp_reliability__roi_table.csv",
        "supp_annotation_boundary.png": "plot_data/supp_annotation_boundary__summary.csv",
    }
    for name, sources in supp_figs.items():
        add(
            f"supplementary figure: {name}", f"originals/supplementary_figures/{name}", "scripts/supp_plot_fixes.py",
            sources, "pp (MAE), fraction, unitless, cost proxy units, pixels",
            "plotted directly from frozen/supplementary tables; error_cost_coverage_v2 asserts plotted values equal frozen policies_summary.csv",
            "same conventions as source tables; specimen macro-average for MAE/coverage/wrong-stop; total cost summed over 12 ROIs",
            "3 specimens, 12 ROIs, 48 starter views", "none",
            VERSION, "label-overlap-fixed copy of frozen error-cost-coverage figure; canonical frozen PNG untouched",
        )

    plot_data_specs = [
        ("fig_error_cost_coverage__main_policies.csv", "error-cost-coverage main policies", "policy, coverage, accepted_mae_pp, accepted_iou, wrong_stop fractions, total_cost_proxy, cost_pct_of_always_high", "pp / fraction / unitless / cost proxy", "derived from raw/frozen_v1_outer/policies_summary.csv; cost_pct = 100*cost/130,862,284.8", "specimen macro-average; total cost sum over 12 ROIs", "7 policies x 12 ROIs", "none"),
        ("fig_error_cost_coverage__threshold_curve.csv", "error-cost-coverage adaptive threshold sweep", "threshold_T, coverage, macro_mae_pp, wrong_stop_all, macro_wrong_stop_accepted, total_cost_proxy_all_rois, escalated_rois", "T unitless / pp / fraction / cost proxy", "derived from raw/frozen_v1_outer/budget_sweep.csv kind=adaptive_threshold", "specimen macro-average; total cost sum", "10 thresholds x 12 ROIs", "none"),
        ("fig_error_cost_coverage__random_budget_curve.csv", "error-cost-coverage random budget sweep (per seed)", "kind, setting, seed, n, coverage, mae_pp, macro_mae_pp, wrong stops, total cost, escalated_rois", "pp / fraction / cost proxy", "derived from budget_sweep.csv kind=random_budget", "per-seed policy metrics over 12 ROIs", "5 k-levels x 20 seeds", "none"),
        ("fig_error_cost_coverage__random_budget_k_summary.csv", "error-cost-coverage random budget sweep (per k mean)", "k, n_seeds, mean cost, mean/sd macro MAE, mean wrong-stop, mean escalated", "pp / cost proxy", "mean/sd(ddof=1) over 20 seeds per k", "mean over seeds of per-seed 12-ROI metrics", "5 k-levels x 20 seeds", "none"),
        ("fig_error_cost_coverage__random_equal_cost_summary.csv", "equal-cost random comparator summary", "metric, mean, sd, min, max, n_seeds", "mixed per metric", "derived from frozen summary.json random_equal_cost_seed_summary", "mean/sd(ddof=1)/min/max over 20 seeds", "20 seeds x 12 ROIs", "none"),
        ("fig_error_cost_coverage__starter_controls.csv", "starter Otsu controls", "policy, coverage, mae_pp, iou, wrong-stop, cost_proxy_per_roi, cost_proxy_x12", "pp / fraction / unitless / cost proxy", "from results/public_otsu/summary.json; cost_x12 = 12*cost_proxy", "starter specimen macro-average; cost at 12 ROIs", "12 ROIs", "starter quality_gate_abstain has coverage 0.33; off-scale in v2 main panel"),
        ("fig_decision_trace_examples__adaptive_rows.csv", "decision trace examples (adaptive rows)", "roi, specimen, prediction, reference, error_pp, iou, accepted, wrong_stop, reason, requested, cost_proxy, risk_at_stop_pp, reliability_score, stop_stage, low_pred, se_raw, se_pred, high_pred, fused_low_se, fused_high_se, mask_iou_low_se, mask_risk_low_se, mask_iou_high_se, mask_risk_high_se", "fraction / pp / unitless / cost proxy", "derived from raw/frozen_v1_outer/rows.csv policy=METRIX_adaptive, full precision (same rows as fig_decision_trace__per_roi.csv)", "per ROI (no averaging)", "12 ROIs", "none"),
        ("fig_decision_trace__per_roi.csv", "decision trace per ROI (adaptive)", "roi, specimen, prediction, reference, error_pp, iou, accepted, wrong_stop, reason, requested, cost_proxy, risk_at_stop_pp, reliability_score, low/se/high predictions, fused fractions, mask IoUs/risks", "fraction / pp / unitless / cost proxy", "derived from raw/frozen_v1_outer/rows.csv policy=METRIX_adaptive, full precision", "per ROI (no averaging)", "12 ROIs", "none"),
        ("fig_risk_coverage__threshold_curve.csv", "risk-coverage threshold curve", "same as threshold curve", "pp / fraction / cost proxy", "budget_sweep adaptive_threshold rows", "specimen macro-average", "10 thresholds x 12 ROIs", "none"),
        ("fig_risk_coverage__per_roi_by_threshold.csv", "risk-coverage per-ROI by threshold", "policy, roi, specimen, prediction_fraction, reference_fraction, error_pp, accepted, cost_proxy, decision_threshold", "fraction / pp / cost proxy", "derived from thawed threshold_sensitivity_rows.csv (frozen read-only source)", "per ROI", "10 thresholds x 12 ROIs", "none"),
        ("fig_per_specimen__per_specimen_metrics.csv", "per-specimen metrics all policies", "policy, specimen, n_rois, n_accepted, coverage, all_region_mae_pp, accepted_mae_pp, IoUs, wrong-stop fractions, total/mean cost", "pp / fraction / unitless / cost proxy", "derived from raw/frozen_v1_outer/rows.csv via supplementary aggregation", "within specimen mean, then macro across 3 specimens", "10 policies x 3 specimens", "none"),
        ("supp_policy_comparison__macro.csv", "supp policy comparison (macro)", "policy, n_accepted, coverage, all_region_mae_pp, accepted_mae_pp, IoUs, wrong-stop fractions, total/mean cost, cost_pct, description", "pp / fraction / unitless / cost proxy", "raw/supplementary/d_policy_comparison.csv copy", "specimen macro-average; total cost sum", "10 policies x 12 ROIs", "exploratory se_high policy uses frozen SE-low offset on SE-high (assumption)"),
        ("supp_policy_comparison__per_roi.csv", "supp policy comparison (per ROI)", "policy, roi, prediction, reference, signed error, error, iou, accepted, wrong_stop, reason, requested, cost_proxy, risk, reliability", "fraction / pp / unitless / cost proxy", "raw/supplementary/d_policy_per_roi.csv copy", "per ROI", "10 policies x 12 ROIs", "none"),
        ("supp_matched_controls__cost_coverage_144.csv", "matched cost+coverage controls (144)", "control_id, escalated_roi, abstained_roi, coverage, all_region_mae_pp, accepted_mae_pp, IoUs, wrong-stop fractions, total cost, n_wrong_stop", "pp / fraction / unitless / cost proxy", "exhaustive 12x12 enumeration; all cost 20,552,089.6 and coverage 11/12", "specimen macro-average; total cost sum", "144 controls x 12 ROIs", "none"),
        ("supp_matched_controls__single_escalation_12.csv", "matched cost controls (12 single escalations)", "control_id, escalated_roi, metrics", "pp / fraction / unitless / cost proxy", "exhaustive 12 single escalations, accept all; all cost 20,552,089.6, coverage 1.00", "specimen macro-average; total cost sum", "12 controls x 12 ROIs", "none"),
        ("supp_matched_controls__pair_coverage_12.csv", "matched coverage pair-cost controls (12)", "control_id, abstained_roi, metrics", "pp / fraction / unitless / cost proxy", "exhaustive 12 abstentions on fixed pair, cost 10,066,329.6, coverage 11/12", "specimen macro-average; total cost sum", "12 controls x 12 ROIs", "coverage-matched only, not cost-matched"),
        ("supp_boundary_decomposition__summary.csv", "boundary decomposition summary", "view, band_px, mean absolute/signed error, pixel counts, macro shares, signed contributions", "pp / pixels / fraction", "reference mask interior=erode2, band=dilate2 minus erode2, exterior=~dilate2 (8-connected 3x3); every XOR pixel in exactly one class", "specimen macro-average of shares; mean over ROIs for pp contributions", "4 views x 12 ROIs", "label-aware diagnostic"),
        ("supp_boundary_decomposition__per_roi.csv", "boundary decomposition per ROI", "roi, specimen, view, reference/pred px, signed/abs error, counts, shares, contributions", "pp / pixels / fraction", "as summary", "per ROI x view", "48 rows", "label-aware diagnostic"),
        ("supp_reliability__roi_table.csv", "reliability diagnostics per ROI", "all fractions, biases, errors, D_low, D_high, mask IoUs, fraction gaps, view range, threshold spread, error>5pp flags", "fraction / pp / unitless", "derived from frozen fold evidence (re-derived and verified vs frozen rows); D=1-IoU(BSE,SE)", "per ROI", "12 ROIs", "none"),
        ("supp_reliability__associations.csv", "reliability score associations", "prediction_family, score, target, n_pos/neg, auroc, exact permutation p, Spearman rho/p, excl. Nital outlier, no-Nital, LOSO range", "unitless AUROC/rho, p-values", "AUROC rank-based with exact permutation over all C(n,n_pos) label assignments; Spearman with 20,000-draw MC permutation (seed 20261217)", "per ROI n=12", "n=12 (8 pos/4 neg for fused/adaptive)", "scores marked NOT online are diagnostic only"),
        ("supp_annotation_boundary__summary.csv", "annotation-boundary sensitivity summary", "policy, k_px, coverage, reference fraction, all-region/accepted MAE, IoUs, wrong-stop fractions, n tolerance crossings", "pp / fraction / unitless / pixels", "reference eroded/dilated +/-1..2 px (8-connected 3x3, border=matrix); frozen predictions/decisions/offset unchanged", "specimen macro-average", "6 policies x 5 perturbations x 12 ROIs", "assumption-based sensitivity, not corrected truth"),
        ("supp_annotation_boundary__per_roi.csv", "annotation-boundary sensitivity per ROI", "policy, roi, k_px, prediction, reference baseline/perturbed, error baseline/perturbed, accepted, wrong_stop, crossing flags, IoUs", "pp / fraction / unitless", "as summary", "per ROI", "420 rows", "assumption-based sensitivity"),
        ("supp_view_effects__per_roi.csv", "per-ROI detector / dwell effects", "view fractions, signed/abs errors, IoUs, paired differences (high-low, SE-check-low, stage2-stage1), helps flags", "fraction / pp / unitless", "paired absolute-error differences; negative = second-named option lower abs error", "per ROI", "12 ROIs", "none"),
        ("supp_specimen_jackknife.csv", "leave-one-specimen-out / cluster jackknife", "policy, metric, macro value, specimen min/max, LOSO min/max, jackknife SE, t critical, descriptive interval, per-specimen and LOSO values", "same as metric", "jackknife SE=sqrt((k-1)/k*sum((theta_minus_i-mean)^2)), k=3; interval=theta +/- t(0.975,df=2)*SE", "effective n=3 specimens", "7 policies x 6 metrics", "descriptive only; not a formal CI"),
        ("supp_reliability__fraction_level_bins.csv", "fraction-level error bins", "prediction_family, binning_variable, fraction_bin, n, mean abs/signed error, mean D_low, n_over_5pp", "pp / fraction / count", "bins: <0.25, 0.25-0.35, 0.35-0.45, >=0.45; reference bins are evaluation-only", "mean within bin", "12 ROIs per family", "tiny bins (n=1-6)"),
        ("per_roi_evidence_table.csv", "joined per-ROI evidence table (all analyses)", "roi, specimen, fold, se_offset, reference, 4 view predictions/dwell/cost, calibrated SE, fused stage1/2, adaptive outcome, D_low/D_high, mask IoUs, signed biases and abs errors per view/fusion, IoUs per view", "fraction / pp / unitless / s / cost proxy", "join of re-derived fold evidence + frozen/supplementary per-ROI tables; full precision", "per ROI (12 rows)", "12 ROIs", "se_high_calibrated applies the frozen SE-low offset to SE-high (exploratory assumption)"),
    ]
    for fname, panel, cols, units, formula, agg, n, excl in plot_data_specs:
        add(panel, f"plot_data/{fname}", "scripts/supp_build_figure_package.py", cols, units, formula, agg, n, excl, VERSION, "plot-ready CSV")

    # images
    for sub, folder, kind, source, formula, n in [
        ("sem_crops", "images/sem_crops", "raw SEM crop (stored 8-bit grayscale, no text/axes)", "data/processed/images/<roi>__<view>.npy", "as stored in starter processed data (uint8); no normalization applied for display", 48),
        ("reference_masks", "images/reference_masks", "reference mask (binary 0/255)", "data/processed/labels/<roi>.npy", "boolean magenta EutecticCarbides_all annotation, 1024x1024", 12),
        ("predicted_masks", "images/predicted_masks", "predicted mask (binary 0/255)", "re-derived frozen fold model (same logic as frozen rows; verified exact)", "Otsu threshold on per-image 1st/99th-percentile normalized view; dark carbide polarity fitted on training ROIs", 48),
        ("segmentation_labels", "images/segmentation_labels", "segmentation label map (RGB: TP green (0,200,80), FP red (230,60,50), FN blue (60,120,235), TN dark gray (40,40,40))", "predicted mask vs reference mask", "TP=truth&pred, FP=~truth&pred, FN=truth&~pred, TN=~truth&~pred", 48),
        ("disagreement_maps", "images/disagreement_maps", "cross-detector XOR disagreement map (binary 0/255; white=XOR)", "predicted masks bse_low/se_low and bse_high/se_low", "XOR of the two predicted masks", 24),
        ("boundary_evidence", "images/boundary_evidence", "reference boundary-band map (RGB: interior carbide magenta (255,0,255), +/-2 px band yellow (255,220,0), exterior matrix (30,30,30))", "reference mask", "interior=erode2, band=dilate2 & ~interior, exterior=~dilate2; 8-connected 3x3 structuring element, border=matrix", 12),
        ("per_roi_strips", "images/per_roi_strips", "text-free 12-panel strip per ROI: 4 raw views, reference mask, 4 predicted masks (bse_low, se_low, bse_high, se_high), 2 XOR maps (low-vs-se, high-vs-se), boundary map; each panel resized 384x384", "images/sem_crops + masks + disagreement + boundary maps", "nearest-neighbor resize to 384x384; concatenated left-to-right, no text/axes", 12),
    ]:
        files = sorted(p.relative_to(pkg).as_posix() for p in (pkg / folder).glob("*.png"))
        for f in files:
            add(f"{kind}: {Path(f).stem}", f, "scripts/supp_build_figure_package.py", source, "pixel intensity 0-255; mask/class encoding as stated", formula, "per ROI (x view where applicable)", f"{len(files)} files in set; n_rois=12, views=4", "none", f"{VERSION} / masks from METRIX-v1-frozen fold models", "no text or axes burned into panel")

    # raw tables
    raw_files = sorted(
        p.relative_to(pkg).as_posix()
        for base in ("raw/frozen_v1_outer", "raw/frozen_v1_inner", "raw/supplementary")
        for p in (pkg / base).glob("*") if p.is_file()
    )
    for f in raw_files:
        add("raw numerical result", f, "scripts/supp_build_figure_package.py (copy)", "see DATA-DICTIONARY.md", "as stated in DATA-DICTIONARY.md", "copied byte-identical from frozen or supplementary outputs", "as stated in DATA-DICTIONARY.md", "see DATA-DICTIONARY.md", "none", "METRIX-v1-frozen + " + VERSION, "raw full-precision source")

    for f in extra_files:
        add("package documentation / script", f, "scripts/supp_build_figure_package.py (copy)", "-", "-", "-", "-", "-", "-", VERSION, "")

    # Guarantee zero unlisted on-disk/ZIP files: any file not covered by an
    # explicit row above gets a descriptive fallback manifest row.
    listed = {r["file"] for r in rows}
    for path in sorted(p for p in pkg.rglob("*") if p.is_file()):
        rel = path.relative_to(pkg).as_posix()
        if rel in listed:
            continue
        if rel == "raw/frozen_sha256.txt":
            add(
                "raw numerical integrity record: frozen SHA256 checksums",
                rel, "scripts/supp_build_figure_package.py (copy of results/supplementary/frozen-sha256-after.txt)",
                "SHA256 hex digest + file path for 16 frozen files (results/v1_outer 12 + results/v1_inner 4)",
                "hex digest (unitless)", "SHA256 of each frozen file (read-only, unchanged before/after supplementary run)",
                "one line per frozen file", "16 frozen files", "none",
                "METRIX-v1-frozen (commit 07f8d9d)", "proves frozen results were not modified",
            )
        else:
            add(
                "package file", rel, "scripts/supp_build_figure_package.py",
                "see DATA-DICTIONARY.md", "as stated in DATA-DICTIONARY.md",
                "copied or generated deterministically by the package builder",
                "as stated in DATA-DICTIONARY.md", "see DATA-DICTIONARY.md", "none",
                VERSION, "fallback manifest entry ensuring every package file is listed",
            )
        listed.add(rel)

    manifest_fields = [
        "figure_or_panel", "file", "source_script", "source_columns", "units",
        "formula_or_normalization", "aggregation", "sample_counts", "exclusions",
        "experiment_version", "notes",
    ]
    _write_csv(pkg / "FIGURE-MANIFEST.csv", rows, fieldnames=manifest_fields)
    return len(rows)


def write_data_dictionary(pkg: Path, bundle, image_counts):
    supp = pkg.parent.parent / "results" / "supplementary"
    md = f"""# METRIX — Figure Source Package: Data Dictionary and Provenance

- Package version: `{VERSION}`
- Frozen experiment version: **METRIX v1** (`docs/v1-freeze.md`, commit `07f8d9d`; frozen outer results produced by `scripts/run_outer.py` once after freeze)
- Supplementary analysis version: `{supp_common.SUPP_VERSION}` (new code `src/reliable_sem/supp_*.py`; script `scripts/supp_run_all.py`; outputs copied to `raw/supplementary/`)
- Scope: Standard Starter data only — 3 specimens (AsCast, Q980_0h_WC, Q980_9h_AC), 12 ROIs (Overview/Detail x Nital/Vilella), 4 registered views per ROI (bse_low, se_low, bse_high, se_high), 1024x1024 crops, 48 starter images. Extended Dataset (HCCI 774-image archive) was **not used** (HOLD / CONDITIONAL GO; no downloads/processing for this package).
- **Disclosure:** {DISCLOSURE}
- Data licence: HCCI dataset CC BY 4.0 (DOI 10.5281/zenodo.21931379; Bachmann, Stiefel, Müller and Mücklich). Code MIT (starter). Derived crops/masks/labels are redistributed here for transparency with attribution; dataset rights are separate from the code licence.
- Cost proxy: `sum over distinct requested views of dwell_seconds * 1e6 * pixel_count` (`pixel_count = 1024*1024 = 1,048,576`), units called "cost proxy units". `dwell_s` = 0.3e-6 or 0.5e-6 (low), 10e-6 (high). Low view cost = 314,572.8 or 524,288 units; high-dwell view cost = 10,485,760 units for every ROI. **Not** instrument time, electron dose or live acquisition.
- Fraction error: `error_pp = 100 * abs(prediction_fraction - reference_fraction)` in percentage points (pp); tolerance = 5 pp.
- Aggregation: metrics averaged within each specimen, then equal-weight macro-average across the 3 specimens; total cost proxy summed over the 12 ROIs (mean per ROI = total/12). Effective n is about 3 specimens.
- Coverage = accepted ROIs / all ROIs. Wrong-stop/all = accepted ROIs with error>5 pp / all ROIs. Wrong-stop/accepted = accepted ROIs with error>5 pp / accepted ROIs (undefined/null if a specimen has no accepted ROI; skipped in macro).
- All-region MAE = mean error over all 12 ROIs, including abstained ROIs at their final reported estimate (for abstained high-stage ROI: mean of raw bse_high and calibrated se_low). Accepted MAE = mean error over accepted ROIs only. The difference between them is the point of abstention: abstention avoids *accepting* an error; it does not remove the reported estimate/error.
- IoU = |prediction mask AND reference mask| / |prediction mask OR reference mask|; accepted IoU averages accepted ROIs (mask of the stage used for the reported fraction); all-region IoU averages all ROIs; null for the training-mean control (no meaningful segmentation).
- Outer-test exposure: `scripts/diagnose_views.py` previously printed evaluator-only outer predictions/labels for all 12 ROIs; all outer numbers and all supplementary analyses are retrospective/post-hoc, not independent pristine confirmation. T=0.70 and modeling choices were fixed on training-only inner validation before the frozen outer run.

## 1. Directory map

| Path | Contents |
|---|---|
| `raw/frozen_v1_outer/` | Frozen METRIX v1 outer results: `rows.csv` (84 rows = 7 policies x 12 ROIs), `policies_summary.csv` (37 rows), `budget_sweep.csv` (110 rows), `threshold_sensitivity_rows.csv` (120 rows), `random_rows.csv` (240 rows), `summary.json`. Byte-identical copies; SHA256 in `raw/frozen_sha256.txt`. |
| `raw/frozen_v1_inner/` | Training-only inner validation artifacts: `summary.json`, `rows.csv` (1200 rows), `view_metrics.csv` (720 rows), `mask_gate_instances.json` (24 inner instances used to re-derive the inner T=0.70 gate). |
| `raw/supplementary/` | All supplementary tables/JSON/CSV from `results/supplementary/` (list in `supp_outputs_manifest.csv`). |
| `plot_data/` | Plot-ready CSV per figure/panel (see FIGURE-MANIFEST.csv). |
| `originals/` | Original frozen figures (byte-identical copies) and supplementary figures generated by `scripts/supp_plot_fixes.py`. |
| `images/` | Real SEM crops and derived image panels without text/axes: reference masks, predicted masks, segmentation labels, disagreement maps, boundary maps, per-ROI strips. Counts: {json.dumps(image_counts)}. |
| `scripts/` | Plot/reproduction scripts (frozen plot scripts + supplementary scripts + notebook harness). |
| `FIGURE-MANIFEST.csv` | File-level manifest: figure/panel, source script, columns, units, formula, aggregation, sample counts, exclusions, version. |
| `DATA-DICTIONARY.md` | This file. |

## 2. Image panel encodings (all 1024x1024 unless noted)

- `images/sem_crops/<roi>__<view>.png`: stored 8-bit grayscale starter crop (`data/processed/images/<roi>__<view>.npy`, uint8), no text/axes, no display normalization. Views: `bse_low`, `se_low`, `bse_high`, `se_high`.
- `images/reference_masks/<roi>__reference_mask.png`: binary 0/255 reference annotation (magenta `EutecticCarbides_all` class). Approximate annotation, not physical truth.
- `images/predicted_masks/<roi>__<view>__predicted_mask.png`: binary 0/255 Otsu mask for the held-out specimen fold model. Otsu threshold on the per-image 1st/99th-percentile normalized image; bright/dark polarity fitted on training ROIs only (all four views dark in all three outer folds). `se_high` is NOT used by frozen v1; its mask is exported for completeness only. Re-derivation reproduces all 72/72 frozen policy rows exactly (max abs diff 0.0).
- `images/segmentation_labels/<roi>__<view>__segmentation_labels.png`: RGB label map: TN matrix (40,40,40), TP carbide (0,200,80), FP (230,60,50), FN (60,120,235). Label-aware evaluation diagnostic only; never used by decisions.
- `images/disagreement_maps/<roi>__<name>_vs_se_low__xor.png`: binary 0/255 XOR between predicted masks (`bse_low` or `bse_high` vs `se_low`). White = disagreement. Frozen reliability signal uses `D = 1 - IoU = XOR_pixels / union_pixels`.
- `images/boundary_evidence/<roi>__reference_boundary_map_pm2px.png`: RGB: interior carbide (255,0,255), boundary band within ±2 px (255,220,0), exterior matrix (30,30,30). Interior = 8-connected 3x3 erosion of reference by 2 iterations; dilated = same dilation; band = dilated & ~interior; exterior = ~dilated; image border treated as matrix. Partition is a diagnostic assumption, not corrected truth.
- `images/per_roi_strips/<roi>__panel_strip_no_text.png`: 12 panels of 384x384 each (nearest-neighbor resize) concatenated left→right: [bse_low, se_low, bse_high, se_high raw crops] [reference mask] [bse_low pred, se_low pred, bse_high pred, se_high pred] [XOR bse_low vs se_low] [XOR bse_high vs se_low] [reference boundary map]. No text or axes.

## 3. Frozen v1 column definitions

### `raw/frozen_v1_outer/rows.csv` (84 rows: 7 policies x 12 ROIs)
| Column | Definition / unit |
|---|---|
| `policy` | `training_mean`, `METRIX_fixed_low`, `METRIX_fixed_high`, `METRIX_se_calibrated`, `METRIX_pair`, `METRIX_high_pair`, `METRIX_adaptive` |
| `specimen`, `roi` | specimen id (3) and ROI id (12, held out in its fold) |
| `prediction_fraction` | reported fraction [0,1]; for abstained ROI the final stage-2 fused estimate (not accepted) |
| `reference_fraction` | reference magenta fraction [0,1] |
| `error_pp` | 100*|prediction_fraction - reference_fraction| (pp); all-region error for every ROI including abstained |
| `iou` | IoU of reported stage mask vs reference mask [0,1]; null for training_mean |
| `accepted` | True/False (abstained ROI False) |
| `reason`, `requested` | machine-readable reason code; `;`-joined distinct requested views |
| `cost_proxy` | per-ROI cost proxy units = sum over requested views of dwell_s*1e6*1048576 |
| `risk_at_stop_pp`, `reliability_score` | 100*D at stop (pp), and 1-D, where D = 1 - IoU(BSE mask, SE mask) [0,1] |
| `stop_stage` | `low`, `low+se`, `high+se` etc. |
| `wrong_stop` | accepted AND error_pp > 5 pp |
| `low_pred`, `se_raw`, `se_pred`, `high_pred` | raw BSE-low fraction, raw SE-low fraction, calibrated SE-low = clip(se_raw + se_offset, 0, 1), raw BSE-high fraction [0,1] |
| `fused_low_se`, `fused_high_se` | 0.5*(low_pred+se_pred), 0.5*(high_pred+se_pred) [0,1] |
| `mask_iou_low_se`, `mask_risk_low_se` | IoU(BSE-low mask, SE mask) and 1 - that IoU |
| `mask_iou_high_se`, `mask_risk_high_se` | IoU(BSE-high mask, SE mask) and 1 - that IoU |
| `outer_fold_held_out`, `held_out_specimen` | specimen held out in that outer fold |
| `decision_threshold` | frozen T = 0.70 (pp-unrelated; mask disagreement fraction) |

### `raw/frozen_v1_outer/policies_summary.csv` (37 rows), `budget_sweep.csv` (110), `threshold_sensitivity_rows.csv` (120), `random_rows.csv` (240), `summary.json`
- `policies_summary.csv`: `policy, n_rois, n_accepted, coverage, mae_pp (accepted MAE), iou (accepted IoU), wrong_stop_fraction_of_all, wrong_stop_fraction_of_accepted, cost_proxy (mean per ROI), total_cost_proxy_all_rois` (specimen macro-average except totals).
- `budget_sweep.csv`: `kind` (`adaptive_threshold` or `random_budget`), `setting` (T or k per fold), `seed`, `n`, `coverage`, `mae_pp` (pooled accepted), `macro_mae_pp` (specimen macro accepted), `macro_iou`, `wrong_stop_all`, `wrong_stop_accepted`, `macro_wrong_stop_accepted`, `total_cost_proxy_all_rois`, `escalated_rois`.
- `threshold_sensitivity_rows.csv`: same per-ROI schema as rows.csv with `policy = METRIX_adaptive_T<T>` for T in 0.50..0.95 step 0.05 (10 thresholds x 12 ROIs); `decision_threshold` = T.
- `random_rows.csv`: per-ROI rows for 20 seeds (0-19) of the equal-cost random comparator (`random_equal_cost_seedXX`), per-fold escalation count equal to frozen adaptive (1, inside AsCast fold), accept all, stage-1/stage-2 paired fusion; `seed` column.
- `summary.json`: frozen config, fold metadata (SE offsets, base polarity parameters), policies, 20-seed summary, budget sweep, exposure disclosure, cautions. `mae_pp` = accepted MAE; `iou` = accepted IoU; `cost_proxy` in `policies` = mean per ROI.

### `raw/frozen_v1_inner/`
- `summary.json`: training-only inner-validation candidates (10 configs) x 3 outer-fold contexts. `candidates` = configs; `outer_folds[f].configs[cid].view_metrics[view]` etc.
- `rows.csv` (1200 rows): inner per-ROI policy rows with `policy` in fixed_low/fixed_high/sequential_full/sequential_no_se/sequential_no_abstain, `config_id`, `method`, `calibration`, `feature_set`, `outer_fold_held_out`, `inner_validation_specimen`, `error_pp`, `iou`, `accepted`, `cost_proxy`, etc.
- `view_metrics.csv` (720 rows): per inner ROI x config x view: `prediction_fraction, reference_fraction, error_pp, iou, risk_pp`.
- `mask_gate_instances.json` (24 instances): inner hold-out instances with `ref, low, high, se_raw, se_cal, fuse_low, fuse_high, dis_low, dis_high, iou_low, iou_high, iou_se, cost{...}` used to re-derive the inner T=0.70 gate metrics quoted in `docs/v1-freeze.md` (AUROC 0.6875, coverage 0.9167, accepted MAE 8.9969 pp, all-region MAE 11.6260 pp, cost 41,104,179.2).

## 4. Supplementary table dictionaries (full column lists in CSV headers; key definitions)

Common: n=12 outer ROIs (3 specimens x 4 ROIs), tolerance 5 pp, units pp unless fraction; `signed_error_pp = 100*(prediction - reference)`, positive = over-estimate.

### `a_view_errors.csv` (96 rows = 12 ROIs x 8 view/prediction labels)
`view_label` in bse_low, se_low_raw, se_low_cal, bse_high, se_high_raw, se_high_cal, fused_low_se, fused_high_se; `calibrated` flag; `prediction_fraction`, `reference_fraction`, `signed_error_pp`, `abs_error_pp`, `iou`, `within_5pp`, `dwell_s` (source view), `cost_proxy` (source view), `se_offset_fold` (for calibrated rows). `se_high_cal` applies the frozen SE-low offset to SE-high — exploratory assumption; `se_high` is not part of frozen v1.

### `a_specimen_bias.csv` (3 specimens x 8 view labels)
`n_rois`, mean prediction/reference, `mean_signed_error_pp`, `sd_signed_error_pp` (ddof=1), `mae_pp`, `max_abs_error_pp`, `n_over_5pp`, `mean_iou`.

### `a_calibration_diagnostics.json`
`per_fold_offset_estimation`: `offset_pp_recomputed` (mean training cross-fit residual reference-raw_SE), `offset_se_pp` = residual_sd/sqrt(8), normal-approx interval, `residuals_by_training_specimen_mean_pp`, `training_records` (8 per fold). Pooled signed SE bias raw vs calibrated, per-specimen mean signed errors. Pooled calibrated SE bias is exactly 0.0 because fold offsets are training means and the 3 held-out specimens average those training means by construction; per-specimen residual bias remains.

### `a_region_error_decomposition.csv` (48 rows = 12 ROIs x 4 views) and `a_error_decomposition_summary.csv` (4 views)
Per ROI x view: `reference_px`, `prediction_fraction`, `signed_error_pp`, `abs_error_pp`, `iou`, `xor_error_px`, `fp_total_px`, `fn_total_px`, `interior_fn_px`, `exterior_fp_px`, `boundary_band_fp_px`, `boundary_band_fn_px`, `boundary_band_error_px`, `share_*_of_error` (XOR partition sums to 1 when error>0), `signed_contribution_*_pp` (sum to signed_error_pp), `within_5pp`, `band_px=2`, `boundary_band_share_of_image`, `boundary_band_share_of_reference`. Summary: mean pp metrics, specimen-macro shares, mean signed contributions.

### `a_threshold_sensitivity.csv` / `_summary.csv`
Per ROI x view: Otsu threshold `t` on normalized image; fractions at `t-0.02`, `t`, `t+0.02` with fitted polarity; `fraction_spread_pp = 100*|f(t+0.02)-f(t-0.02)|`. Image-only measurement robustness check (no labels).

### `a_view_spread.csv`
Per ROI: raw 4-view min/max/range_pp/sd_pp (raw bse_low, se_low, bse_high, se_high fractions), mask mean equals fraction check, mask shape.

### `b_reliability_roi_table.csv` (12 rows)
All per-ROI predictions, signed biases, abs errors, `D_low = mask_risk_low_se`, `D_high = mask_risk_high_se`, mask IoUs, `abs_se_cal_minus_low_pp`, `abs_se_cal_minus_high_pp`, `raw_view_range_pp`, `threshold_spread_*_pp`, `adaptive_*`, and boolean `error_*_gt_5pp` flags.

### `b_reliability_associations.csv` (46 rows)
`prediction_family`, `score`, `score_column`, `availability` (online / after high acquisition / NOT online / evaluation-only), `target = abs_error_gt_5pp`, `n`, `n_positive`, `n_negative`, `auroc` (higher score = higher predicted risk; rank-based, ties 0.5), `exact_perm_p_greater` (one-sided), `exact_perm_p_two_sided` (|AUROC-0.5|), `n_permutations = C(n,n_pos)` (495 for 8/4) — **these nominal ROI-level permutation p-values are exploratory/unclustered only**: they treat the 12 ROIs as exchangeable and ignore clustering within 3 specimens, so they cannot support specimen-generalizable significance claims; see `h_cluster_aware_reliability.json` for the descriptive cluster-aware review — `spearman_rho_score_vs_abs_error`, `spearman_p_asymptotic` (scipy t-approx), `spearman_p_perm_mc` (20,000-draw MC permutation, seed 20261217), `auroc_excl_nital_outlier` (excludes AsCast_Detail_Nital), `auroc_excl_all_nital_rois` (n=6), `auroc_loso_min/max` (leave-one-specimen-out over 3 folds of 8 ROIs), `auroc_loso_by_held_out_specimen`.

### `h_cluster_aware_reliability.json` (new; specimen-cluster-aware descriptive review of D_low)
Answer to the ROI-level clustering critique of the reliability tests. Keys: `score = D_low`, `target = abs_error_gt_5pp`, `n_rois = 12`, `n_specimens = 3`, `per_specimen` (n_rois, n_positive, n_negative, auroc, both_classes_present; here AsCast 2pos/2neg AUROC 1.0, Q980_0h_WC 2pos/2neg AUROC 1.0, Q980_9h_AC 4pos/0neg AUROC null/undefined), `within_specimen_two_sided_permutation` (exact enumeration of 36 within-specimen label assignments preserving per-specimen positive counts; pooled AUROC 0.875, pooled one-sided p=0.0277778, two-sided 0.0277778, specimen-macro AUROC 1.0, macro one-sided p=0.0277778, two-sided 0.0555556 — descriptive only because it cannot create additional specimen clusters), `loso_by_excluded_specimen` (AsCast 1.0, Q980_0h_WC 0.8333, Q980_9h_AC 0.875; `loso_min/max` 0.8333/1.0), `cluster_jackknife_se` 0.10015, `t_crit_df_95pct` 4.3027, `descriptive_interval_low/high` 0.4441/1.3059 (pooled AUROC ± t×SE; descriptive only, not a formal CI, endpoint can exceed [0,1]), `nominal_unclustered_roi_level_test` (auroc 0.875; 495 permutations; perm_p_greater 0.0242424; perm_p_two_sided 0.0484848; interpretation labels it EXPLORATORY/UNCLUSTERED), `fragility` (excl. Nital outlier ROI AsCast_Detail_Nital AUROC 0.8571, 7 pos, unclustered p2=0.0727; excl. all Nital ROIs n=6 AUROC 0.6667, 3 pos, unclustered p2=0.7), `interpretation` (effective n=3 specimens; no specimen-generalizable significance claim). Confound: within-specimen discrimination is aligned with ROI type/etchant/magnification (AsCast positives both Nital / negatives both Vilella; Q980_0h_WC positives both Overview / negatives both Detail; Q980_9h_AC all positive), so within-specimen AUROC cannot be attributed to D_low alone. `supp_summary.json` key_results also records `immediate_abstain_vs_adaptive` (51.0204% cost-proxy reduction and limitations) and `cluster_aware_reliability_D_low`.

### `b_fraction_level_bins.csv`
`prediction_family`, `binning_variable` (`predicted_fraction` or `reference_fraction_evaluation_only`), `fraction_bin` (`lt_0.25`, `0.25_to_0.35`, `0.35_to_0.45`, `ge_0.45`), `n_rois`, `mean_abs_error_pp`, `mean_signed_error_pp`, `mean_D_low`, `n_over_5pp`, `rois`.

### `c_per_roi_view_effects.csv` (12 rows) / `c_view_effect_summary.csv`
Per ROI x view fractions, signed/abs errors, IoUs, >5pp flag; paired differences (negative = second-named option has lower abs error): `bse_high_minus_bse_low_abs_error_pp`, `se_low_cal_minus_bse_low_abs_error_pp`, `se_high_cal_minus_se_low_cal_abs_error_pp`, `upgrade_stage2_minus_stage1_abs_error_pp`, `se_high_fused_exploratory_minus_stage2_abs_error_pp`, plus `*_helps_vs_*` booleans and `stage2_minus_stage1_wrong_side_5pp`. Summary: counts of help/hurt and mean differences by specimen.

### `d_policy_comparison.csv` (10 rows), `d_policy_per_specimen.csv` (30 rows), `d_policy_per_roi.csv` (120 rows)
`policy` names: bse_low_only_accept_all, bse_high_only_accept_all, bse_only_gate_abstain_high, bse_only_gate_abstain_mean, se_calibrated_only_accept_all, pair_fused_accept_all, pair_gate_immediate_abstain_no_upgrade, high_pair_accept_all, adaptive_upgrade_T070, exploratory_se_high_fused_accept_all. Columns: `is_frozen_equivalent`, `n_rois`, `n_accepted`, `coverage`, `all_region_mae_pp`, `accepted_mae_pp`, `all_region_iou`, `accepted_iou`, `wrong_stop_fraction_of_all`, `wrong_stop_fraction_of_accepted`, `total_cost_proxy`, `mean_cost_proxy`, `cost_pct_of_always_high` (always-high = 130,862,284.8), `description`. Per-specimen & per-ROI files expand the same metrics; per-ROI adds `signed_error_pp`, `wrong_stop`, `reason`, `requested`, `risk_at_stop_pp`, `reliability_score`, `stop_stage`. Macro averaging is primary; for frozen adaptive, pooled/micro across the 11 accepted ROIs is accepted MAE 8.6579 pp, wrong-stop/accepted 7/11=0.6364 and accepted IoU 0.5121 (vs macro 8.2005 / 0.6111 / 0.5209).
- `bse_only_gate_*`: D_bse = 1 - IoU(bse_low mask, bse_high mask); accept if D_bse <= 0.70 else abstain; cost low+high. On all 12 ROIs D_bse <= 0.70, so it accepts all 12 (equals always-high).
- `pair_gate_immediate_abstain_no_upgrade` (post-hoc, not frozen v1; scoped to T=0.70): accept pair if D_low <= 0.70 else abstain immediately, no high view; cost low+se = 10,066,329.6 vs adaptive 20,552,089.6 — **51.02% reduction under replay** ((20,552,089.6−10,066,329.6)/20,552,089.6 = 0.51018; 7.7% vs 15.7% of always-high), the cost identity of one `bse_high` view on the single escalated ROI — with unchanged accepted MAE 8.2005 pp, coverage 11/12 (0.9167), accepted IoU 0.5209, wrong-stop/all 0.5833 and wrong-stop/accepted 0.6111; all-region MAE 11.3020 vs 11.3152 pp. Limitations: wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro per specimen; pooled 0.6364); coverage 11/12 not all; cost proxy = dwell_s*1e6*pixel_count, not real acquisition time or electron dose; retrospective/post-hoc on an already-exposed outer test with effective n≈3 specimens; at T=0.70 upgrade changed no accept/abstain decision and flipped 0/12 tolerance statuses, but decisions differ at T=0.50/0.60/0.65 (T-grid below); not a free/unconditional improvement and not evidence high-dwell is never useful.
- `exploratory_se_high_fused_accept_all`: acquire all four views; report mean(raw bse_high, SE_high + frozen SE-low offset); cost low+se+2*high. Offset transfer assumption applies.

### `d_immediate_abstain_tgrid.csv` (10 rows, thresholds 0.50-0.95)
Supplementary post-hoc T-grid: frozen adaptive upgrade rows at each threshold from frozen `threshold_sensitivity_rows.csv` vs immediate abstention without high-dwell purchase (accept stage-1 pair if D_low <= T else abstain; stage-1 estimate and pair cost always). Columns: `decision_threshold`, `adaptive_n_accepted`, `adaptive_coverage`, `adaptive_all_region_mae_pp`, `adaptive_accepted_mae_pp`, `adaptive_accepted_iou`, `adaptive_wrong_stop_fraction_of_all`, `adaptive_wrong_stop_fraction_of_accepted`, `adaptive_total_cost_proxy`, `adaptive_n_escalated`, `immediate_n_accepted`, `immediate_coverage`, `immediate_all_region_mae_pp`, `immediate_accepted_mae_pp`, `immediate_accepted_iou`, `immediate_wrong_stop_fraction_of_all`, `immediate_wrong_stop_fraction_of_accepted`, `immediate_total_cost_proxy`, `n_accept_abstain_decisions_changed`, `changed_rois`, `cost_proxy_reduction_vs_adaptive_pct_at_same_T`. At T=0.70-0.90 decisions are identical because no ROI has D_low between 0.684 and 0.925 (data sparsity, not robustness); decisions differ on 3 / 2 / 2 ROIs at T=0.50 / 0.60 / 0.65 (e.g., at T=0.65 adaptive escalates 5 ROIs and coverage is 0.75 vs 0.5833). At T=0.70 the 51.02% saving is the one-`bse_high`-view cost identity on one escalated ROI; not evidence high-dwell is never useful.

### `e_matched_cost_single_escalation.csv` (12), `e_matched_cost_coverage_144.csv` (144), `e_matched_coverage_pair_12.csv` (12), `e_control_summary.json`
Exhaustive enumeration (no seeds): (1) escalate exactly one of 12 ROIs, accept all, cost 20,552,089.6; (2) escalate one ROI x abstain one ROI = 144 controls, cost 20,552,089.6 and coverage 11/12, matching frozen adaptive — a **12 x 12 enumeration grid, not independent draws**; (3) abstain one ROI on fixed pair, cost 10,066,329.6 and coverage 11/12 (coverage-matched, not cost-matched). Columns: control ids, `escalated_roi`, `abstained_roi`, `coverage`, `all_region_mae_pp`, `accepted_mae_pp`, `all_region_iou`, `accepted_iou`, `wrong_stop_fraction_of_all`, `wrong_stop_fraction_of_accepted`, `total_cost_proxy`, `n_accepted`, `n_wrong_stop_accepted`. `e_control_summary.json`: distribution (n, mean, sd ddof=1, min, q25, median, q75, max) and adaptive comparison (counts better/equal/worse, fraction at least as good, empirical percentile = descriptive position in the grid; for MAE/wrong-stop lower is better, for IoU/coverage higher is better). **Positions are NOT p-values or significance tests:** among the 144 grid points, adaptive accepted MAE has 7 lower / 1 equal / 136 worse, mainly because the gate abstained on the single worst ROI (1 of 12 possible abstentions = 1/12 chance under random abstention); all-region MAE has 96 lower / 12 equal / 36 higher. Frozen 20-seed equal-cost summary is reference only: seeds 0-19 accept all 12 (coverage 1.00, NOT matched coverage) and sample only 4 possible single-ROI subsets in the AsCast fold, so seed SD (+/-0.06) overstates information; exact enumeration of all 12 single-ROI escalations gives 11.232 +/- 0.187 pp (10.678-11.364).

### `f_replay_trace.csv` (37 rows) / `f_replay_audit_summary.json`
One row per decision point per ROI (non-escalated 3 rows: steps 0-2; escalated 4 rows: steps 0-3). Columns: `fold_id, specimen_id, roi_id, step, acquired_view` ('' at step 0), `observation_cost, cumulative_cost, fraction_hat, reliability_score, available_evidence` (`;`-joined views observed so far), `candidate_action, decision` (ACQUIRE/ACCEPT/ABSTAIN), `reason_code` (INITIAL_VIEW_REQUIRED, PAIRED_CROSS_DETECTOR_CHECK, RISK_BELOW_THRESHOLD, VIEW_DISAGREEMENT, NO_USEFUL_VIEW), `model_version, d_low, d_high, mask_pair_iou_at_stop` (IoU between the BSE mask used at stop and the SE mask; blank on non-terminal rows), `threshold, se_offset, accepted_final, reported_fraction_final` (terminal rows only). Audit: allowed sequences only, 0 label accesses (poison loader), deterministic rerun identical, 0 violations, matches frozen adaptive rows.

### `g_provenance_audit.json`, `g_checks.csv`, `g_provenance_table.csv`
Provenance table: item, choice, chosen_on, data_used, verified_from_artifacts (verified / documented_only), evidence. Checks: structural label separation, guarded label access, exact recomputation of 37 frozen policies, T=0.70 sensitivity equality, random seed summary recompute, inner gate re-derivation. Fold metadata: SE offsets and base polarity parameters.

### `h_specimen_metrics.csv` (21 rows), `h_loso_jackknife.csv` (42 rows), `h_loso_jackknife.json`
Per policy x specimen metrics (coverage, all_region_mae_pp, accepted_mae_pp, accepted_iou, wrong-stop fractions). Jackknife: `macro_value_all3`, `specimen_min/max/range`, `loso_min/max`, `jackknife_se = sqrt((k-1)/k * sum_i (theta_minus_i - mean)^2)`, `t_crit_df2_95pct` (4.3027), `descriptive_interval_low/high = macro +/- t*SE` (not a formal CI; can extend outside [0,1] for fractions; n=3 specimen clusters), per-specimen and LOSO values. AUROC-specific cluster-aware descriptives are in `h_cluster_aware_reliability.json` (above).

### `h_annotation_boundary_summary.csv` (35 rows = 7 policies x 5 perturbations), `h_annotation_boundary_per_roi.csv` (420), `h_annotation_boundary_reference.csv` (60), `h_annotation_boundary_crossings.csv`
`k_px` in {{-2,-1,0,1,2}} (negative = erode reference [shrink carbide], positive = dilate); `perturbation` label; `reference_fraction_perturbed`; `error_pp_baseline`, `error_pp`, `delta_error_pp_vs_original`, `tolerance_crossing` (error crosses 5 pp vs original), `wrong_stop_status_changed`, `iu_baseline/perturbed`. Summary: coverage (unchanged, label-free), `mean_reference_fraction`, all-region/accepted MAE, IoUs, wrong-stop fractions, `n_wrong_stop_accepted`, `n_tolerance_crossings_vs_original`, `n_wrong_stop_status_changed_vs_original`. Assumption-based sensitivity, not corrected truth; frozen predictions/decisions/SE offset unchanged.

### `supp_summary.json` / `supp_analysis_results.json` / `supp_outputs_manifest.csv`
Machine-readable headline results, environment versions (Python/numpy/scipy), verification assertions, frozen SHA256 before/after (16 files unchanged), per-file output manifest with sha256 and row counts.

## 5. Exclusions and conditions
- No ROI, specimen or view is excluded from any reported metric; all 12 ROIs / 3 specimens are always included. The training-mean control has null IoU by design. `se_high` is not part of frozen v1 and appears only as explicitly labelled exploratory rows/columns. Inner-validation metrics cover 24 fold-context rows (12 ROIs x 2 inner contexts) and are training-only diagnostic evidence, not outer performance.
- All numbers are conditional on: Standard Starter dataset (48 images, 12 approximate masks), per-image percentile normalization, Otsu thresholds, frozen SE additive offsets, T=0.70, 5 pp tolerance, dwell-based cost proxy, and the disclosed prior outer-test exposure.
- No model was refit, no threshold or hyperparameter selected, and no frozen results file was modified by any supplementary script (verified by SHA256 before/after).
"""
    (pkg / "DATA-DICTIONARY.md").write_text(md, encoding="utf-8")


def write_readme(pkg: Path, image_counts, manifest_rows, n_files):
    text = f"""# METRIX — Figure Source Package

**dFRYX LAB · Microscopy Hackathon 3 · Challenge 3.19 — Know When to Stop**

Package version `{VERSION}`. This is the canonical source package for preparing METRIX figures: full-precision raw results, plot-ready CSVs per figure/panel, real SEM image panels without text/axes, original figures, plot-generation scripts, a file-level `FIGURE-MANIFEST.csv` ({manifest_rows} rows; every one of the {n_files} files in this package and ZIP is listed, including `FIGURE-MANIFEST.csv` itself), and a complete `DATA-DICTIONARY.md`.

> **Disclosure.** {DISCLOSURE}

## Contents
- `raw/frozen_v1_outer/`, `raw/frozen_v1_inner/` — byte-identical copies of frozen METRIX v1 results (SHA256 in `raw/frozen_sha256.txt`).
- `raw/supplementary/` — all supplementary/post-hoc analysis outputs (measurement checks, boundary decomposition, specimen bias/calibration, reliability associations, specimen-cluster-aware reliability review `h_cluster_aware_reliability.json`, per-ROI view effects, policy comparison, immediate-abstain vs upgrade T-grid `d_immediate_abstain_tgrid.csv`, exact matched-cost/matched-coverage controls, strict replay trace, provenance audit, annotation-boundary sensitivity, LOSO/jackknife).
- `plot_data/` — plot-ready CSV per figure/panel, including a joined `per_roi_evidence_table.csv`.
- `originals/frozen_v1_outer_figures/` — original frozen figures (untouched).
- `originals/supplementary_figures/` — supplementary figures including `error_cost_coverage_v2.png` (label-overlap-fixed version of the frozen error–cost–coverage figure; the canonical frozen figure `results/v1_outer/error_cost_coverage.png` was NOT modified).
- `images/` — real 1024x1024 SEM crops (`sem_crops/`, 48), reference masks (12), Otsu predicted masks (48), 4-class segmentation label maps (48), XOR disagreement maps (24), reference boundary-band maps (12), and text-free 12-panel per-ROI strips (12). Counts: `{json.dumps(image_counts)}`.
- `scripts/` — frozen plot scripts + supplementary plot/build/reproduction scripts.
- `FIGURE-MANIFEST.csv`, `DATA-DICTIONARY.md`, `SHA256SUMS.txt`.

## Reproduction
```powershell
$env:PYTHONPATH='src'
python scripts/supp_run_all.py          # supplementary tables -> results/supplementary (re-derives fold models, guards labels, verifies frozen rows)
python scripts/supp_plot_fixes.py       # supplementary figures -> results/supplementary/figures
python scripts/supp_build_figure_package.py  # rebuilds this package + ZIP
```
All supplementary outputs are deterministic (fixed seeds for Monte-Carlo permutation p only; exact enumeration for controls). Frozen results (`results/v1_outer/**`, `results/v1_inner/**`) are read-only and verified unchanged by SHA256.

## Key numbers (frozen v1 + supplementary)
- Frozen primary `METRIX_adaptive` (T=0.70): coverage 0.9167 (11/12), **all-region MAE 11.3152 pp** (primary error comparison), accepted MAE 8.2005 pp macro (pooled/micro 8.6579 pp), accepted IoU 0.5209 (pooled 0.5121), wrong-stop/all 0.5833, wrong-stop/accepted 0.6111 macro (pooled 7/11=0.6364), total cost proxy 20,552,089.6 (15.7% of always-high 130,862,284.8). All-region MAE is about the same as always-accept pair 11.3020 pp and equal-cost random mean 11.266 pp (seeds 0-19 11.27+/-0.06 have only 4 distinct subsets in AsCast fold, so seed SD overstates information; exact 12-ROI enumeration 11.232+/-0.187); abstention avoids *accepting* the 40.55 pp error on `AsCast_Detail_Nital` but does not remove that reported estimate/error.
- Most consistent positive finding (improves 2 of 3 held-out specimens): cheap cross-detector pair `bse_low` + calibrated `se_low` fused = 11.3020 pp at 7.7% of always-high cost; per-specimen pair 12.47 / 8.32 / 13.11 pp, and on Q980_9h_AC pair 13.11 is worse than BSE-low 12.72 and BSE-high 9.40. Not a universal improvement.
- Post-hoc `pair_gate_immediate_abstain_no_upgrade` at **T=0.70 only** (cheap low-dwell BSE+SE pair; accept if D_low <= 0.70 else abstain without buying high-dwell BSE) reduces the cumulative cost proxy from 20,552,089.6 to 10,066,329.6 — a **51.02% reduction under replay** ((20,552,089.6−10,066,329.6)/20,552,089.6 = 0.51018; 7.7% vs 15.7% of always-high), the cost identity of one `bse_high` view on the single escalated ROI — with unchanged accepted MAE 8.2005 pp, coverage 11/12 (0.9167), accepted IoU 0.5209, wrong-stop/all 0.5833 and wrong-stop/accepted 0.6111; all-region MAE 11.3020 vs 11.3152 pp. Limitations: wrong-stop remains high (7 accepted errors >5 pp among 11 accepted; macro per specimen); coverage 11/12 not all; cost proxy = dwell_s*1e6*pixel_count, not real acquisition time or electron dose; retrospective/post-hoc on an already-exposed outer test with effective n≈3 specimens; at T=0.70 upgrade changed no accept/abstain decision and flipped 0/12 tolerance statuses, but decisions differ at T=0.50/0.60/0.65 (full T-grid `d_immediate_abstain_tgrid.csv`: 3/2/2 ROIs; at T=0.65 adaptive escalates 5, coverage 0.75 vs 0.5833); not a free/unconditional improvement and not evidence high-dwell is never useful.
- Matched controls are a **12×12 enumeration grid, not independent draws**: among 144 cost+coverage-matched grid points, adaptive accepted MAE has 7 lower / 1 equal / 136 worse, mainly because the gate abstained on the single worst ROI (1/12 possible abstentions) — descriptive position 0.052, **not a significance test and not evidence the gate adds value over random**; all-region MAE 96 lower / 12 equal / 36 higher; 12 coverage-matched pair-cost controls include the identical abstention at half the cost. Equal-cost random seeds 0-19 have coverage 1.00 (NOT matched coverage).
- D_low reliability signal (cluster-aware review): AUROC 0.875; nominal ROI-level exact permutation p-values (one-sided 0.0242, two-sided 0.0485; 495 permutations) are **exploratory/unclustered** and ignore ROI clustering within 3 specimens — no specimen-generalizable significance claim. Specimen-cluster-aware descriptive review (`h_cluster_aware_reliability.json`, effective n=3 specimens): per-specimen AUROC 1.0 (AsCast, 2pos/2neg), 1.0 (Q980_0h_WC, 2pos/2neg), undefined (Q980_9h_AC, 4pos/0neg); within-specimen discrimination is **confounded with ROI type/etchant/magnification**; within-specimen stratified label permutation (36 assignments preserving per-specimen positive counts) pooled one-sided p=0.0278, descriptive only; LOSO 0.833-1.0; jackknife SE 0.100, descriptive interval 0.444-1.306 (not formal CI). Fragile: no-Nital-outlier AUROC 0.857 (unclustered p2=0.0727), no-Nital (n=6) AUROC 0.667, Spearman permutation p=0.109 — real but fragile, driven partly by one gross outlier ROI out of 12.
- SE calibration: single training-fitted offset removes pooled SE bias (+22.26 pp → 0.0 pp), which is an **algebraic identity / zero by fold-mean construction**, not a calibration result; because Otsu is image-only with fixed polarity, training-only cross-fit reduces to the training-ROI residual mean. Per-specimen calibrated-SE bias −11.27 / −2.23 / +13.50 pp is the calibration result.
- Boundary decomposition (±2 px): only 4.8-12.3% of XOR error pixels are in the boundary band; 62-84% are exterior false positives, 11-30% interior false negatives.
- Annotation-boundary sensitivity (±1-2 px reference erosion/dilation): adaptive accepted MAE 7.51-9.66 pp (vs 8.20 original), coverage unchanged, 0-3 tolerance crossings.

## Provenance and rights
- Starter code MIT; dataset CC BY 4.0 (DOI 10.5281/zenodo.21931379). No Extended Dataset data used (HOLD / CONDITIONAL GO; no downloads/processing). No raw data beyond the 48 starter crops is included. No Claude or paid API was used to generate any result in this package.
"""
    (pkg / "README.md").write_text(text, encoding="utf-8")


def normalize_text_eol_crlf(pkg: Path):
    """Force CRLF on all packaged text files so SHA256SUMS matches Git checkout
    (paired with .gitattributes eol=crlf for package text files). Binary images
    are untouched."""
    exts = {".md", ".py", ".csv", ".json", ".txt"}
    for path in pkg.rglob("*"):
        if path.is_file() and path.suffix.lower() in exts and path.name != "SHA256SUMS.txt":
            data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", b"\r\n")
            path.write_bytes(data)


def write_sha256sums(pkg: Path):
    normalize_text_eol_crlf(pkg)
    lines = []
    for path in sorted(p for p in pkg.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        lines.append(f"{supp_common.sha256_file(path)}  {path.relative_to(pkg).as_posix()}")
    (pkg / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\r\n")


def main():
    root = Path(".")
    pkg = root / "deliverables" / "METRIX-Figure-Source-Package"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    outer = root / "results" / "v1_outer"
    inner = root / "results" / "v1_inner"
    supp = root / "results" / "supplementary"

    print("[1/5] Copying raw numerical results (frozen + supplementary)...", flush=True)
    for sub, files, src in [
        ("raw/frozen_v1_outer", ["rows.csv", "policies_summary.csv", "budget_sweep.csv", "threshold_sensitivity_rows.csv", "random_rows.csv", "summary.json"], outer),
        ("raw/frozen_v1_inner", ["rows.csv", "view_metrics.csv", "summary.json", "mask_gate_instances.json"], inner),
    ]:
        (pkg / sub).mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copyfile(src / name, pkg / sub / name)
    (pkg / "raw" / "supplementary").mkdir(parents=True, exist_ok=True)
    for path in sorted(supp.iterdir()):
        if path.is_file():
            shutil.copyfile(path, pkg / "raw" / "supplementary" / path.name)
    (pkg / "raw" / "frozen_sha256.txt").write_text((supp / "frozen-sha256-after.txt").read_text(encoding="utf-8"), encoding="utf-8")

    print("[2/5] Copying scripts and original figures...", flush=True)
    scripts_dst = pkg / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for name in (
        "plot_v1_results.py", "plot_v1_scientific.py", "supp_run_all.py",
        "supp_plot_fixes.py", "supp_build_figure_package.py", "run_notebook_03.py",
    ):
        src = root / "scripts" / name
        if src.exists():
            shutil.copyfile(src, scripts_dst / name)
    figs_dst = pkg / "originals" / "frozen_v1_outer_figures"
    figs_dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(outer.glob("*.png")):
        shutil.copyfile(path, figs_dst / path.name)
    supp_dst = pkg / "originals" / "supplementary_figures"
    supp_dst.mkdir(parents=True, exist_ok=True)
    for path in sorted((supp / "figures").glob("*.png")):
        shutil.copyfile(path, supp_dst / path.name)

    print("[3/5] Re-deriving fold masks and writing plot-ready CSVs...", flush=True)
    bundle = supp_common.build_supp_evidence(root / "data" / "processed", root / "results" / "v1_outer")
    if not bundle["verified_against_frozen"]:
        raise SystemExit("ERROR: re-derived evidence does not match frozen rows; aborting figure package build")
    build_plot_data(root, pkg, bundle)

    print("[4/5] Exporting image panels (SEM crops, masks, labels, disagreement, boundary, strips)...", flush=True)
    image_counts = export_images(root, pkg, bundle)

    print("[5/5] Writing manifest, data dictionary, README, checksums and ZIP...", flush=True)
    extra_files = ["README.md", "DATA-DICTIONARY.md", "FIGURE-MANIFEST.csv", "SHA256SUMS.txt"]
    extra_files += [f"scripts/{p.name}" for p in sorted(scripts_dst.glob("*"))]
    manifest_rows = build_manifest(root, pkg, bundle, image_counts, extra_files)
    write_data_dictionary(pkg, bundle, image_counts)
    n_files_final = sum(1 for p in pkg.rglob("*") if p.is_file()) + 2  # + README.md (written next) + SHA256SUMS.txt
    write_readme(pkg, image_counts, manifest_rows, n_files_final)
    write_sha256sums(pkg)

    zip_path = root / "deliverables" / "METRIX-Figure-Source-Package.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(p for p in pkg.rglob("*") if p.is_file()):
            zf.write(path, arcname=f"METRIX-Figure-Source-Package/{path.relative_to(pkg).as_posix()}")
    n_files = sum(1 for p in pkg.rglob("*") if p.is_file())
    manifest_count = len(_read_csv(pkg / "FIGURE-MANIFEST.csv"))
    listed_files = {r["file"] for r in _read_csv(pkg / "FIGURE-MANIFEST.csv")}
    on_disk = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()}
    unlisted = sorted(on_disk - listed_files)
    missing = sorted(listed_files - on_disk)
    assert n_files == manifest_count, (n_files, manifest_count)
    assert not unlisted and not missing, (unlisted, missing)
    with zipfile.ZipFile(zip_path) as zf:
        names = {n.split("METRIX-Figure-Source-Package/", 1)[1] for n in zf.namelist() if not n.endswith("/")}
        assert names == on_disk, (len(names), len(on_disk))
        bad = zf.testzip()
        assert bad is None, bad
    print(f"Figure package built: {pkg} ({n_files} files, manifest rows={manifest_rows}, unlisted=0, missing=0, zip entries={len(names)}, testzip=None)")
    print(f"ZIP: {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB) sha256={supp_common.sha256_file(zip_path)}")


if __name__ == "__main__":
    main()
