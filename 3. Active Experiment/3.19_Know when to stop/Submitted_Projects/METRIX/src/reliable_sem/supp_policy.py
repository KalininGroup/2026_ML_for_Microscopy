"""Supplementary (c, d, e): per-ROI detector/dwell effects, policy comparison
and exact matched-cost / matched-coverage random controls.

All policies reuse the frozen fold models, frozen predictions and frozen
calibration.  No refit, no threshold search on outer data.  T = 0.70 fixed.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np

from .supp_common import (
    DEFAULT_THRESHOLD,
    DEFAULT_TOLERANCE_PP,
    OUTER_EXPOSURE_NOTE,
    SUPP_VERSION,
    aggregate_policy_rows,
    bse_only_gate_decision_supp,
    build_policy_rows,
    high_pair_decision_supp,
    pair_fusion_decision,
    policy_row_from_decision,
    quality_gate_abstain_decision_supp,
    read_csv,
    se_calibrated_decision_supp,
    se_high_fused_decision_supp,
    write_csv,
    write_json,
)
from .v1_final import decide_final, fixed_high_decision, fixed_low_decision, FinalConfig

ALWAYS_HIGH_COST = 130_862_284.8  # frozen METRIX_fixed_high total cost proxy over 12 ROIs
FROZEN_EQUIVALENCE = {
    "bse_low_only_accept_all": "METRIX_fixed_low",
    "bse_high_only_accept_all": "METRIX_fixed_high",
    "se_calibrated_only_accept_all": "METRIX_se_calibrated",
    "pair_fused_accept_all": "METRIX_pair",
    "high_pair_accept_all": "METRIX_high_pair",
    "adaptive_upgrade_T070": "METRIX_adaptive",
}

POLICY_DESCRIPTIONS = OrderedDict(
    [
        ("bse_low_only_accept_all", "Acquire bse_low only; report raw BSE-low fraction; always accept (frozen METRIX_fixed_low)."),
        ("bse_high_only_accept_all", "Acquire bse_low + bse_high; report raw BSE-high fraction; always accept (frozen METRIX_fixed_high)."),
        ("bse_only_gate_abstain_high", "BSE-only stopping: acquire bse_low then bse_high; accept raw bse_high if 1-IoU(bse_low,bse_high) <= 0.70 else abstain (same final estimate)."),
        ("bse_only_gate_abstain_mean", "BSE-only stopping: same gate; accept mean(raw bse_low, raw bse_high) if gate passes else abstain (same final estimate)."),
        ("se_calibrated_only_accept_all", "Acquire bse_low + se_low; report calibrated SE fraction only; always accept (frozen METRIX_se_calibrated)."),
        ("pair_fused_accept_all", "SE cross-check fixed pair: acquire bse_low + se_low; report mean(raw BSE-low, calibrated SE); always accept (frozen METRIX_pair)."),
        ("pair_gate_immediate_abstain_no_upgrade", "SE cross-check with immediate abstention: acquire bse_low + se_low; accept fused pair if D_low <= 0.70 else abstain immediately (no high-dwell upgrade; same final estimate)."),
        ("high_pair_accept_all", "High-dwell upgrade fixed: acquire bse_low + se_low + bse_high; report mean(raw BSE-high, calibrated SE); always accept (frozen METRIX_high_pair)."),
        ("adaptive_upgrade_T070", "Frozen METRIX_adaptive: cheap pair; accept if D_low <= 0.70; else upgrade to bse_high; accept if D_high <= 0.70 else abstain."),
        ("exploratory_se_high_fused_accept_all", "Exploratory: acquire all four views; report mean(raw BSE-high, SE-high + frozen SE-low offset); always accept. Offset transfer to SE-high is an assumption; not frozen v1."),
    ]
)


def policy_callables():
    def adaptive(rec):
        return decide_final(rec["evidence"], FinalConfig(mask_threshold=DEFAULT_THRESHOLD))

    return OrderedDict(
        [
            ("bse_low_only_accept_all", lambda rec: fixed_low_decision(rec["evidence"])),
            ("bse_high_only_accept_all", lambda rec: fixed_high_decision(rec["evidence"])),
            ("bse_only_gate_abstain_high", lambda rec: bse_only_gate_decision_supp(rec["evidence"], DEFAULT_THRESHOLD, "high")),
            ("bse_only_gate_abstain_mean", lambda rec: bse_only_gate_decision_supp(rec["evidence"], DEFAULT_THRESHOLD, "mean")),
            ("se_calibrated_only_accept_all", lambda rec: se_calibrated_decision_supp(rec["evidence"])),
            ("pair_fused_accept_all", lambda rec: pair_fusion_decision(rec["evidence"])),
            ("pair_gate_immediate_abstain_no_upgrade", lambda rec: quality_gate_abstain_decision_supp(rec["evidence"])),
            ("high_pair_accept_all", lambda rec: high_pair_decision_supp(rec["evidence"])),
            ("adaptive_upgrade_T070", adaptive),
            (
                "exploratory_se_high_fused_accept_all",
                lambda rec: se_high_fused_decision_supp(
                    rec["evidence"], rec["view_raw"]["se_high"], rec["se_offset"]
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# (d) Policy comparison
# ---------------------------------------------------------------------------
def run_policy_comparison(evidence_bundle, output_dir=None, tolerance_pp=DEFAULT_TOLERANCE_PP):
    records = evidence_bundle["records"]
    policies = policy_callables()
    per_roi, per_specimen, macro = build_policy_rows(records, policies, tolerance_pp)

    # Verify the six frozen-equivalent policies reproduce frozen rows exactly.
    frozen_rows = read_csv(Path(evidence_bundle["outer_dir"]) / "rows.csv")
    frozen_by_key = {(r["policy"], r["roi"]): r for r in frozen_rows}
    verification = {"pairs": [], "max_abs_prediction_diff": 0.0, "mismatches": []}
    for supp_name, frozen_name in FROZEN_EQUIVALENCE.items():
        supp_rows = [r for r in per_roi if r["policy"] == supp_name]
        for r in supp_rows:
            fr = frozen_by_key[(frozen_name, r["roi"])]
            diff = abs(r["prediction_fraction"] - float(fr["prediction_fraction"]))
            verification["max_abs_prediction_diff"] = max(verification["max_abs_prediction_diff"], diff)
            checks = {
                "prediction": diff <= 1e-9,
                "accepted": r["accepted"] == (fr["accepted"] == "True"),
                "reason": r["reason"] == fr["reason"],
                "requested": r["requested"] == fr["requested"],
                "cost": abs(r["cost_proxy"] - float(fr["cost_proxy"])) <= 1e-6,
                "error": abs(r["error_pp"] - float(fr["error_pp"])) <= 1e-9,
            }
            if not all(checks.values()):
                verification["mismatches"].append({"policy": supp_name, "roi": r["roi"], **checks})
        verification["pairs"].append({"supp_policy": supp_name, "frozen_policy": frozen_name, "n_rois": len(supp_rows)})
    verification["all_frozen_equivalents_match"] = len(verification["mismatches"]) == 0

    # all-region MAE for the frozen adaptive policy from frozen rows (for cross-check)
    adaptive_frozen = [r for r in frozen_rows if r["policy"] == "METRIX_adaptive"]
    adaptive_agg = aggregate_policy_rows(
        [
            {
                "specimen": r["specimen"], "accepted": r["accepted"] == "True",
                "error_pp": float(r["error_pp"]), "iou": float(r["iou"]), "cost_proxy": float(r["cost_proxy"]),
            }
            for r in adaptive_frozen
        ],
        tolerance_pp,
    )

    macro_rows = []
    for name in policies:
        m = dict(macro[name])
        m["policy"] = name
        m["description"] = POLICY_DESCRIPTIONS[name]
        m["cost_pct_of_always_high"] = 100.0 * m["total_cost_proxy"] / ALWAYS_HIGH_COST
        m["is_frozen_equivalent"] = name in FROZEN_EQUIVALENCE
        macro_rows.append(m)
    ordered_cols = [
        "policy", "is_frozen_equivalent", "n_rois", "n_accepted", "coverage",
        "all_region_mae_pp", "accepted_mae_pp", "all_region_iou", "accepted_iou",
        "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted",
        "total_cost_proxy", "mean_cost_proxy", "cost_pct_of_always_high", "description",
    ]
    macro_rows = [{k: r.get(k) for k in ordered_cols} for r in macro_rows]

    result = {
        "supp_version": SUPP_VERSION,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "units": "fractions [0,1]; MAE in pp; IoU unitless [0,1]; total cost proxy = sum over 12 ROIs of dwell_seconds*1e6*pixel_count over distinct requested views (proxy, not time/dose)",
        "n_rois": len(records),
        "tolerance_pp": tolerance_pp,
        "threshold": DEFAULT_THRESHOLD,
        "always_high_cost_reference": ALWAYS_HIGH_COST,
        "verification_vs_frozen": verification,
        "adaptive_frozen_all_region_mae_pp": adaptive_agg["all_region_mae_pp"],
        "adaptive_frozen_accepted_mae_pp": adaptive_agg["accepted_mae_pp"],
        "macro_rows": macro_rows,
        "per_specimen_rows": per_specimen,
        "per_roi_rows": per_roi,
    }
    if output_dir is not None:
        out = Path(output_dir)
        write_csv(out / "d_policy_comparison.csv", macro_rows, fieldnames=ordered_cols)
        write_csv(out / "d_policy_per_specimen.csv", per_specimen)
        write_csv(out / "d_policy_per_roi.csv", per_roi)
        write_json(out / "d_policy_verification.json", verification)
    return result


# ---------------------------------------------------------------------------
# (c) Per-ROI view-level detector / dwell effects
# ---------------------------------------------------------------------------
def run_immediate_abstain_threshold_grid(evidence_bundle, output_dir=None, tolerance_pp=DEFAULT_TOLERANCE_PP):
    """Supplementary T-grid (0.50-0.95): frozen adaptive upgrade vs post-hoc
    immediate abstention without buying high-dwell BSE.

    Reads only frozen outer artifacts (threshold_sensitivity_rows.csv and
    rows.csv); no refit, no re-selection.  At each threshold T the immediate
    comparator accepts the stage-1 pair if D_low <= T and abstains otherwise
    (reported estimate = stage-1 fused pair; cost = low+SE pair).  The frozen
    adaptive rows at T include escalation and stage-2 estimates exactly as
    recorded.  Explicitly scoped post-hoc/retrospective; at T=0.70 the two
    policies differ only by the one unneeded high-dwell view on the abstained
    ROI (same decisions), while at some other thresholds decisions change.
    """
    outer = Path(evidence_bundle["outer_dir"])
    ts_rows = read_csv(outer / "threshold_sensitivity_rows.csv")
    frozen_rows = read_csv(outer / "rows.csv")
    pair_by_roi = {r["roi"]: r for r in frozen_rows if r["policy"] == "METRIX_pair"}
    thresholds = sorted({float(r["decision_threshold"]) for r in ts_rows})
    rows = []
    for T in thresholds:
        tr = [r for r in ts_rows if abs(float(r["decision_threshold"]) - T) <= 1e-9]
        adaptive_rows = []
        immediate_rows = []
        n_escalated = 0
        n_changed = 0
        changed_rois = []
        for r in tr:
            roi = r["roi"]
            acc_a = r["accepted"] == "True"
            if "bse_high" in r["requested"]:
                n_escalated += 1
            adaptive_rows.append(
                {
                    "specimen": r["specimen"],
                    "accepted": acc_a,
                    "error_pp": float(r["error_pp"]),
                    "iou": float(r["iou"]) if r["iou"] not in ("", None) else None,
                    "cost_proxy": float(r["cost_proxy"]),
                }
            )
            d_low = float(r["mask_risk_low_se"])
            acc_i = d_low <= T + 1e-12
            err_i = 100.0 * abs(float(r["fused_low_se"]) - float(r["reference_fraction"]))
            pr = pair_by_roi[roi]
            iou_i = float(pr["iou"]) if acc_i and pr["iou"] not in ("", None) else None
            immediate_rows.append(
                {
                    "specimen": r["specimen"],
                    "accepted": acc_i,
                    "error_pp": err_i,
                    "iou": iou_i,
                    "cost_proxy": float(pr["cost_proxy"]),
                }
            )
            if acc_a != acc_i:
                n_changed += 1
                changed_rois.append(roi)
        a = aggregate_policy_rows(adaptive_rows, tolerance_pp=tolerance_pp)
        i = aggregate_policy_rows(immediate_rows, tolerance_pp=tolerance_pp)
        saving = 100.0 * (a["total_cost_proxy"] - i["total_cost_proxy"]) / a["total_cost_proxy"]
        rows.append(
            {
                "decision_threshold": T,
                "adaptive_n_accepted": sum(1 for r in adaptive_rows if r["accepted"]),
                "adaptive_coverage": a["coverage"],
                "adaptive_all_region_mae_pp": a["all_region_mae_pp"],
                "adaptive_accepted_mae_pp": a["accepted_mae_pp"],
                "adaptive_accepted_iou": a["accepted_iou"],
                "adaptive_wrong_stop_fraction_of_all": a["wrong_stop_fraction_of_all"],
                "adaptive_wrong_stop_fraction_of_accepted": a["wrong_stop_fraction_of_accepted"],
                "adaptive_total_cost_proxy": a["total_cost_proxy"],
                "adaptive_n_escalated": n_escalated,
                "immediate_n_accepted": sum(1 for r in immediate_rows if r["accepted"]),
                "immediate_coverage": i["coverage"],
                "immediate_all_region_mae_pp": i["all_region_mae_pp"],
                "immediate_accepted_mae_pp": i["accepted_mae_pp"],
                "immediate_accepted_iou": i["accepted_iou"],
                "immediate_wrong_stop_fraction_of_all": i["wrong_stop_fraction_of_all"],
                "immediate_wrong_stop_fraction_of_accepted": i["wrong_stop_fraction_of_accepted"],
                "immediate_total_cost_proxy": i["total_cost_proxy"],
                "n_accept_abstain_decisions_changed": n_changed,
                "changed_rois": ";".join(changed_rois),
                "cost_proxy_reduction_vs_adaptive_pct_at_same_T": saving,
            }
        )
    result = {
        "supp_version": SUPP_VERSION,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "scope": (
            "Post-hoc/retrospective supplementary threshold-grid comparison on frozen outer artifacts; "
            "not frozen v1, not a threshold re-selection. Immediate comparator uses stage-1 pair estimate; "
            "frozen adaptive rows at each T are reported as recorded."
        ),
        "note": (
            "At T=0.70 decisions are identical between frozen adaptive upgrade and immediate abstention; "
            "escalation changes accept/abstain decisions at other thresholds (see n_accept_abstain_decisions_changed). "
            "The 51.02% cost-proxy reduction at T=0.70 is the identity of one bse_high view on one escalated ROI; "
            "it is not evidence that high-dwell imaging is never useful. Cost proxy = dwell_s*1e6*pixel_count, "
            "not real acquisition time or electron dose; effective n ~ 3 specimens (12 ROIs)."
        ),
        "threshold_grid": rows,
    }
    if output_dir is not None:
        write_csv(Path(output_dir) / "d_immediate_abstain_tgrid.csv", rows)
    return result


def run_view_effect_analysis(evidence_bundle, output_dir=None, tolerance_pp=DEFAULT_TOLERANCE_PP):
    rows = []
    for rec in evidence_bundle["records"]:
        ev = rec["evidence"]
        ref = rec["truth_fraction"]
        truth = rec["truth"]
        offset = rec["se_offset"]
        se_high_raw = rec["view_raw"]["se_high"]
        se_high_cal = float(np.clip(se_high_raw + offset, 0.0, 1.0))

        def iou_of(mask):
            union = np.count_nonzero(mask | truth)
            return float(np.count_nonzero(mask & truth) / union) if union else 1.0

        views = {
            "bse_low": (ev.low_pred, ev.low_mask),
            "se_low_raw": (ev.se_raw, ev.se_mask),
            "se_low_cal": (ev.se_pred, ev.se_mask),
            "bse_high": (ev.high_pred, ev.high_mask),
            "se_high_raw": (se_high_raw, rec["view_masks"]["se_high"]),
            "se_high_cal": (se_high_cal, rec["view_masks"]["se_high"]),
            "fused_low_se": (ev.fused_low_se, ev.low_mask),
            "fused_high_se": (ev.fused_high_se, ev.high_mask),
        }
        err = {k: 100.0 * abs(p - ref) for k, (p, _) in views.items()}
        bias = {k: 100.0 * (p - ref) for k, (p, _) in views.items()}
        row = {
            "roi": rec["roi"],
            "specimen": rec["specimen"],
            "held_out_specimen": rec["held_out_specimen"],
            "se_offset_pp": 100.0 * offset,
            "reference_fraction": float(ref),
        }
        for k, (p, mask) in views.items():
            row[f"{k}_fraction"] = float(p)
            row[f"{k}_signed_error_pp"] = float(bias[k])
            row[f"{k}_abs_error_pp"] = float(err[k])
            row[f"{k}_iou"] = iou_of(mask)
            row[f"{k}_over_5pp"] = bool(err[k] > tolerance_pp)
        row.update(
            {
                # Detector change at low dwell: raw SE vs raw BSE-low (positive = SE worse)
                "se_low_raw_minus_bse_low_abs_error_pp": err["se_low_raw"] - err["bse_low"],
                "se_low_raw_helps_vs_bse_low": bool(err["se_low_raw"] < err["bse_low"]),
                # SE cross-check with calibration vs BSE-low alone (negative = cross-check helps)
                "se_low_cal_minus_bse_low_abs_error_pp": err["se_low_cal"] - err["bse_low"],
                "se_crosscheck_helps_vs_bse_low": bool(err["se_low_cal"] < err["bse_low"]),
                # Dwell-time increase on BSE: high vs low (negative = high dwell helps)
                "bse_high_minus_bse_low_abs_error_pp": err["bse_high"] - err["bse_low"],
                "bse_high_dwell_helps_vs_bse_low": bool(err["bse_high"] < err["bse_low"]),
                "bse_high_minus_bse_low_signed_bias_pp": bias["bse_high"] - bias["bse_low"],
                # Dwell-time increase on SE: high vs low calibrated (negative = high dwell helps)
                "se_high_cal_minus_se_low_cal_abs_error_pp": err["se_high_cal"] - err["se_low_cal"],
                "se_high_dwell_helps_vs_se_low_cal": bool(err["se_high_cal"] < err["se_low_cal"]),
                # Policy-relevant upgrade: stage-2 fused high+SE vs stage-1 fused low+SE
                "upgrade_stage2_minus_stage1_abs_error_pp": err["fused_high_se"] - err["fused_low_se"],
                "upgrade_helps_vs_stage1": bool(err["fused_high_se"] < err["fused_low_se"]),
                # SE-high pair vs stage-2 pair
                "se_high_fused_exploratory_minus_stage2_abs_error_pp": (
                    100.0 * abs(0.5 * (ev.high_pred + se_high_cal) - ref) - err["fused_high_se"]
                ),
                "stage2_abs_error_pp": err["fused_high_se"],
                "stage1_abs_error_pp": err["fused_low_se"],
                "stage2_minus_stage1_wrong_side_5pp": bool(
                    (err["fused_high_se"] > tolerance_pp) != (err["fused_low_se"] > tolerance_pp)
                ),
            }
        )
        rows.append(row)

    def _summary(group, label):
        n = len(group)
        def count(key):
            return int(sum(1 for r in group if r[key]))

        def mean(key):
            return float(np.mean([r[key] for r in group])) if group else None

        return {
            "group": label,
            "n_rois": n,
            "n_bse_high_dwell_helps": count("bse_high_dwell_helps_vs_bse_low"),
            "n_bse_high_dwell_hurts": n - count("bse_high_dwell_helps_vs_bse_low"),
            "mean_bse_high_minus_low_abs_error_pp": mean("bse_high_minus_bse_low_abs_error_pp"),
            "n_se_high_dwell_helps": count("se_high_dwell_helps_vs_se_low_cal"),
            "mean_se_high_minus_se_low_cal_abs_error_pp": mean("se_high_cal_minus_se_low_cal_abs_error_pp"),
            "n_se_crosscheck_helps_vs_bse_low": count("se_crosscheck_helps_vs_bse_low"),
            "mean_se_cal_minus_bse_low_abs_error_pp": mean("se_low_cal_minus_bse_low_abs_error_pp"),
            "n_se_raw_helps_vs_bse_low": count("se_low_raw_helps_vs_bse_low"),
            "n_upgrade_helps_vs_stage1": count("upgrade_helps_vs_stage1"),
            "n_upgrade_hurts_vs_stage1": n - count("upgrade_helps_vs_stage1"),
            "mean_upgrade_stage2_minus_stage1_abs_error_pp": mean("upgrade_stage2_minus_stage1_abs_error_pp"),
            "n_upgrade_wrong_side_5pp": count("stage2_minus_stage1_wrong_side_5pp"),
            "mean_stage1_abs_error_pp": mean("stage1_abs_error_pp"),
            "mean_stage2_abs_error_pp": mean("stage2_abs_error_pp"),
        }

    summary = [_summary(rows, "all_specimens")]
    for specimen in sorted({r["specimen"] for r in rows}):
        summary.append(_summary([r for r in rows if r["specimen"] == specimen], specimen))

    result = {
        "supp_version": SUPP_VERSION,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "units": "fractions [0,1]; errors/differences in pp; IoU unitless; positive abs-error difference means the second-named option is worse",
        "n_rois": len(rows),
        "rows": rows,
        "summary": summary,
    }
    if output_dir is not None:
        out = Path(output_dir)
        write_csv(out / "c_per_roi_view_effects.csv", rows)
        write_csv(out / "c_view_effect_summary.csv", summary)
    return result


# ---------------------------------------------------------------------------
# (e) Matched-cost and matched-coverage random controls
# ---------------------------------------------------------------------------
def _dist(values):
    arr = np.asarray([float(v) for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "q25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "q75": float(np.percentile(arr, 75)),
        "max": float(arr.max()),
    }


def _aggregate_control(recs, escalated_idx, abstained_idx, tolerance_pp):
    rows = []
    total_cost = 0.0
    for i, rec in enumerate(recs):
        ev = rec["evidence"]
        escalated = i == escalated_idx
        abstained = i == abstained_idx
        prediction = ev.fused_high_se if escalated else ev.fused_low_se
        mask = ev.high_mask if escalated else ev.low_mask
        truth = rec["truth"]
        union = np.count_nonzero(mask | truth)
        iou_val = float(np.count_nonzero(mask & truth) / union) if union else 1.0
        err = 100.0 * abs(prediction - rec["truth_fraction"])
        cost = ev.low_cost + ev.se_cost + (ev.high_cost if escalated else 0.0)
        total_cost += cost
        accepted = not abstained
        rows.append(
            {
                "specimen": rec["specimen"],
                "accepted": accepted,
                "error_pp": err,
                "iou": iou_val,
                "cost_proxy": cost,
            }
        )
    agg = aggregate_policy_rows(rows, tolerance_pp)
    return {
        "coverage": agg["coverage"],
        "all_region_mae_pp": agg["all_region_mae_pp"],
        "accepted_mae_pp": agg["accepted_mae_pp"],
        "all_region_iou": agg["all_region_iou"],
        "accepted_iou": agg["accepted_iou"],
        "wrong_stop_fraction_of_all": agg["wrong_stop_fraction_of_all"],
        "wrong_stop_fraction_of_accepted": agg["wrong_stop_fraction_of_accepted"],
        "total_cost_proxy": float(total_cost),
        "n_accepted": agg["n_accepted"],
        "n_wrong_stop_accepted": int(sum(1 for r in rows if r["accepted"] and r["error_pp"] > tolerance_pp)),
    }


def _compare_to_adaptive(control_rows, adaptive, metric):
    vals = np.asarray([float(r[metric]) for r in control_rows], dtype=float)
    a = float(adaptive[metric])
    better = int(np.sum(vals < a - 1e-12))
    equal = int(np.sum(np.abs(vals - a) <= 1e-12))
    worse = int(np.sum(vals > a + 1e-12))
    higher_is_better = metric in ("accepted_iou", "coverage")
    if higher_is_better:
        better = int(np.sum(vals > a + 1e-12))
        equal = int(np.sum(np.abs(vals - a) <= 1e-12))
        worse = int(np.sum(vals < a - 1e-12))
    return {
        "adaptive_value": a,
        "n_controls_better_than_adaptive": better,
        "n_controls_equal_to_adaptive": equal,
        "n_controls_worse_than_adaptive": worse,
        "n_controls_total": int(len(vals)),
        "fraction_controls_at_least_as_good_as_adaptive": float((better + equal) / len(vals)) if len(vals) else None,
        "empirical_percentile_of_adaptive": float((better + 0.5 * equal) / len(vals)) if len(vals) else None,
    }


def run_matched_controls(evidence_bundle, output_dir=None, tolerance_pp=DEFAULT_TOLERANCE_PP):
    recs = evidence_bundle["records"]
    n = len(recs)
    high_costs = [float(rec["evidence"].high_cost) for rec in recs]
    base_costs = [float(rec["evidence"].low_cost + rec["evidence"].se_cost) for rec in recs]
    base_total = float(sum(base_costs))
    assert max(high_costs) - min(high_costs) < 1e-6, "high-dwell view costs must be equal for exact matching"
    high_cost = float(high_costs[0])

    # Adaptive reference aggregate from frozen rows
    frozen_rows = read_csv(Path(evidence_bundle["outer_dir"]) / "rows.csv")
    adaptive_rows_raw = [r for r in frozen_rows if r["policy"] == "METRIX_adaptive"]
    adaptive = aggregate_policy_rows(
        [
            {
                "specimen": r["specimen"], "accepted": r["accepted"] == "True",
                "error_pp": float(r["error_pp"]), "iou": float(r["iou"]), "cost_proxy": float(r["cost_proxy"]),
            }
            for r in adaptive_rows_raw
        ],
        tolerance_pp,
    )
    adaptive_cmp = {
        "coverage": adaptive["coverage"],
        "all_region_mae_pp": adaptive["all_region_mae_pp"],
        "accepted_mae_pp": adaptive["accepted_mae_pp"],
        "all_region_iou": adaptive["all_region_iou"],
        "accepted_iou": adaptive["accepted_iou"],
        "wrong_stop_fraction_of_all": adaptive["wrong_stop_fraction_of_all"],
        "wrong_stop_fraction_of_accepted": adaptive["wrong_stop_fraction_of_accepted"],
        "total_cost_proxy": adaptive["total_cost_proxy"],
    }

    # (1) Exact matched-cost: escalate exactly one of 12 ROIs, accept all.
    single_rows = []
    for esc in range(n):
        m = _aggregate_control(recs, esc, abstained_idx=-1, tolerance_pp=tolerance_pp)
        single_rows.append(
            {
                "control_id": f"single_escalation__{recs[esc]['roi']}",
                "escalated_roi": recs[esc]["roi"],
                "escalated_specimen": recs[esc]["specimen"],
                **m,
            }
        )
    single_cost_set = sorted({round(r["total_cost_proxy"], 6) for r in single_rows})
    assert len(single_cost_set) == 1
    single_summary = {
        "design": "Exact enumeration of all 12 single-ROI escalations (accept all, coverage 1.0); every subset has identical total cost proxy because all high-dwell views cost the same 10,485,760 units.",
        "n_controls": len(single_rows),
        "cost_proxy_each": single_cost_set[0],
        "adaptive_total_cost_proxy": adaptive["total_cost_proxy"],
        "cost_matches_adaptive_exactly": abs(single_cost_set[0] - adaptive["total_cost_proxy"]) < 1e-6,
        "distribution": {
            metric: _dist([r[metric] for r in single_rows])
            for metric in (
                "coverage", "all_region_mae_pp", "accepted_mae_pp", "all_region_iou",
                "accepted_iou", "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted",
            )
        },
        "adaptive_comparison": {
            metric: _compare_to_adaptive(single_rows, adaptive_cmp, metric)
            for metric in (
                "all_region_mae_pp", "accepted_mae_pp", "accepted_iou",
                "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted",
            )
        },
        "note": "These controls accept all 12 ROIs (coverage 1.00); adaptive has coverage 0.9167 (11/12) at the same cost. Compare matched-coverage controls for like-for-like coverage.",
    }

    # (2) Exact matched-cost AND matched-coverage: escalate one ROI (12 choices)
    #     and abstain on one ROI (12 choices) -> 144 combinations; same cost, coverage 11/12.
    combo_rows = []
    for esc in range(n):
        for abst in range(n):
            m = _aggregate_control(recs, esc, abst, tolerance_pp)
            combo_rows.append(
                {
                    "control_id": f"esc__{recs[esc]['roi']}__abstain__{recs[abst]['roi']}",
                    "escalated_roi": recs[esc]["roi"],
                    "escalated_specimen": recs[esc]["specimen"],
                    "abstained_roi": recs[abst]["roi"],
                    "abstained_specimen": recs[abst]["specimen"],
                    "escalated_equals_abstained": esc == abst,
                    **m,
                }
            )
    combo_cost_set = sorted({round(r["total_cost_proxy"], 6) for r in combo_rows})
    assert len(combo_cost_set) == 1
    matched_coverage = (n - 1) / n
    assert all(abs(r["coverage"] - matched_coverage) < 1e-12 for r in combo_rows)
    combo_summary = {
        "design": "Exact enumeration of 12 escalation choices x 12 abstention choices = 144 controls; all have total cost proxy 20,552,089.6 and coverage 0.9167 (11/12), matching METRIX_adaptive on both cost and coverage. Prediction is stage-2 fusion on the escalated ROI and stage-1 fusion otherwise; abstained ROI remains unaccepted but its final estimate is still included in all-region MAE (as in frozen adaptive).",
        "n_controls": len(combo_rows),
        "cost_proxy_each": combo_cost_set[0],
        "coverage_each": matched_coverage,
        "cost_matches_adaptive_exactly": abs(combo_cost_set[0] - adaptive["total_cost_proxy"]) < 1e-6,
        "coverage_matches_adaptive_exactly": abs(matched_coverage - adaptive["coverage"]) < 1e-12,
        "distribution": {
            metric: _dist([r[metric] for r in combo_rows])
            for metric in (
                "all_region_mae_pp", "accepted_mae_pp", "all_region_iou", "accepted_iou",
                "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted", "n_wrong_stop_accepted",
            )
        },
        "adaptive_comparison": {
            metric: _compare_to_adaptive(combo_rows, adaptive_cmp, metric)
            for metric in (
                "all_region_mae_pp", "accepted_mae_pp", "accepted_iou",
                "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted",
            )
        },
        "note": "No seed or cherry-picking: all 144 combinations are reported. Escalating exactly the ROI that is then abstained (12 of 144 combos, incl. the adaptive choice) automatically yields no accepted wrong stop from that ROI.",
    }

    # (3) Matched-coverage only at cheap-pair cost: abstain one of 12 ROIs, no escalation.
    pair_rows = []
    for abst in range(n):
        rows = []
        total_cost = 0.0
        for i, rec in enumerate(recs):
            ev = rec["evidence"]
            truth = rec["truth"]
            union = np.count_nonzero(ev.low_mask | truth)
            iou_val = float(np.count_nonzero(ev.low_mask & truth) / union) if union else 1.0
            cost = ev.low_cost + ev.se_cost
            total_cost += cost
            rows.append(
                {
                    "specimen": rec["specimen"],
                    "accepted": i != abst,
                    "error_pp": 100.0 * abs(ev.fused_low_se - rec["truth_fraction"]),
                    "iou": iou_val,
                    "cost_proxy": cost,
                }
            )
        agg = aggregate_policy_rows(rows, tolerance_pp)
        pair_rows.append(
            {
                "control_id": f"pair_abstain__{recs[abst]['roi']}",
                "abstained_roi": recs[abst]["roi"],
                "abstained_specimen": recs[abst]["specimen"],
                "escalated_roi": "",
                "escalated_specimen": "",
                "escalated_equals_abstained": False,
                "coverage": agg["coverage"],
                "all_region_mae_pp": agg["all_region_mae_pp"],
                "accepted_mae_pp": agg["accepted_mae_pp"],
                "all_region_iou": agg["all_region_iou"],
                "accepted_iou": agg["accepted_iou"],
                "wrong_stop_fraction_of_all": agg["wrong_stop_fraction_of_all"],
                "wrong_stop_fraction_of_accepted": agg["wrong_stop_fraction_of_accepted"],
                "total_cost_proxy": float(total_cost),
                "n_accepted": agg["n_accepted"],
                "n_wrong_stop_accepted": int(sum(1 for r in rows if r["accepted"] and r["error_pp"] > tolerance_pp)),
            }
        )
    pair_summary = {
        "design": "Exact enumeration of 12 abstention choices on the fixed stage-1 pair (bse_low+se_low, no escalation): coverage 11/12 matched, cost 10,066,329.6 (not cost-matched to adaptive).",
        "n_controls": len(pair_rows),
        "cost_proxy_each": float(sum(base_costs)),
        "coverage_each": matched_coverage,
        "distribution": {
            metric: _dist([r[metric] for r in pair_rows])
            for metric in (
                "all_region_mae_pp", "accepted_mae_pp", "accepted_iou",
                "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted", "n_wrong_stop_accepted",
            )
        },
        "adaptive_comparison": {
            metric: _compare_to_adaptive(pair_rows, adaptive_cmp, metric)
            for metric in (
                "all_region_mae_pp", "accepted_mae_pp", "accepted_iou",
                "wrong_stop_fraction_of_all", "wrong_stop_fraction_of_accepted",
            )
        },
        "note": "Coverage-matched but NOT cost-matched: cheaper than adaptive (7.7% vs 15.7% of always-high).",
    }

    frozen_summary = evidence_bundle["frozen_summary"]
    seeded_reference = frozen_summary.get("random_equal_cost_seed_summary", {})

    result = {
        "supp_version": SUPP_VERSION,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "units": "MAE in pp; IoU unitless; cost proxy units = dwell_seconds*1e6*pixel_count summed over distinct requested views for 12 ROIs; coverage fraction",
        "n_rois": n,
        "tolerance_pp": tolerance_pp,
        "high_view_cost_units": high_cost,
        "base_pair_cost_total_units": base_total,
        "adaptive_reference": adaptive_cmp,
        "single_escalation_matched_cost": single_summary,
        "matched_cost_and_coverage_144": combo_summary,
        "matched_coverage_only_pair_cost_12": pair_summary,
        "frozen_seeded_equal_cost_reference_seeds_0_19": seeded_reference,
        "frozen_seeded_note": (
            "Frozen run_outer.py seeds 0-19 escalated the same per-fold count as adaptive (1 ROI, "
            "inside the AsCast fold only; 4 possible ROIs) and accepted all. Outcome depends on "
            "fold_records ROI ordering used in rng.choice; exhaustive enumeration above removes "
            "seed and ordering dependence."
        ),
    }
    if output_dir is not None:
        out = Path(output_dir)
        write_csv(out / "e_matched_cost_single_escalation.csv", single_rows)
        write_csv(out / "e_matched_cost_coverage_144.csv", combo_rows)
        write_csv(out / "e_matched_coverage_pair_12.csv", pair_rows)
        write_json(
            out / "e_control_summary.json",
            {
                "supp_version": SUPP_VERSION,
                "outer_exposure_note": OUTER_EXPOSURE_NOTE,
                "adaptive_reference": adaptive_cmp,
                "single_escalation_matched_cost": single_summary,
                "matched_cost_and_coverage_144": combo_summary,
                "matched_coverage_only_pair_cost_12": pair_summary,
                "frozen_seeded_equal_cost_reference_seeds_0_19": seeded_reference,
            },
        )
    return result
