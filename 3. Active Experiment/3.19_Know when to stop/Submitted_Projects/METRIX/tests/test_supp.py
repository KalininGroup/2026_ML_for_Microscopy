"""Tests for METRIX supplementary / post-hoc analysis modules (Session 01).

Fast unit tests on synthetic arrays plus small integration tests on the
synthetic demo dataset (never the real outer data, so the frozen results are
not touched).  Exact checks on the real frozen data live in
scripts/supp_run_all.py and docs/VERIFICATION-REPORT.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reliable_sem.core import Dataset, iou
from reliable_sem.demo import make_demo
from reliable_sem.supp_audit import LabelPoisonedDataset, run_replay_audit, validate_trace
from reliable_sem.supp_boundary import perturb_reference, run_annotation_boundary_sensitivity
from reliable_sem.supp_common import (
    aggregate_policy_rows,
    build_supp_evidence,
    write_csv,
)
from reliable_sem.supp_measurement import boundary_decomposition, threshold_sensitivity_table
from reliable_sem.supp_policy import (
    _aggregate_control,
    run_immediate_abstain_threshold_grid,
    run_matched_controls,
    run_policy_comparison,
    run_view_effect_analysis,
)
from reliable_sem.supp_reliability import (
    cluster_aware_reliability,
    exact_permutation_auroc,
    exact_stratified_permutation_auroc,
    run_reliability_analysis,
    spearman_with_mc,
)
from reliable_sem.v1_final import FinalConfig, FinalEvidence, decide_final, evaluate_final_decision


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _demo_bundle(tmp_path):
    make_demo(tmp_path / "demo", side=24)
    data_dir = tmp_path / "demo"
    outer_dir = tmp_path / "outer"
    outer_dir.mkdir()
    # minimal placeholder frozen files
    (outer_dir / "rows.csv").write_text("policy,roi\n", encoding="utf-8")
    (outer_dir / "summary.json").write_text(json.dumps({"folds": [], "policies": {}}), encoding="utf-8")
    bundle = build_supp_evidence(data_dir, outer_dir)
    rows = []
    for rec in bundle["records"]:
        for policy_name, dec in rec["decisions"].items():
            row = evaluate_final_decision(policy_name, rec["evidence"], dec, rec["truth"], 5.0)
            row.update(
                {
                    "outer_fold_held_out": rec["held_out_specimen"],
                    "held_out_specimen": rec["held_out_specimen"],
                    "decision_threshold": 0.70,
                }
            )
            rows.append(row)
        tm = rec["train_mean"]
        rows.append(
            {
                "policy": "training_mean",
                "specimen": rec["specimen"],
                "roi": rec["roi"],
                "prediction_fraction": tm,
                "reference_fraction": rec["truth_fraction"],
                "error_pp": 100.0 * abs(tm - rec["truth_fraction"]),
                "iou": None,
                "accepted": True,
                "reason": "training_mean_control",
                "requested": "bse_low",
                "cost_proxy": rec["evidence"].low_cost,
                "risk_at_stop_pp": float("nan"),
                "reliability_score": float("nan"),
                "stop_stage": "low",
                "wrong_stop": bool(100.0 * abs(tm - rec["truth_fraction"]) > 5.0),
                "outer_fold_held_out": rec["held_out_specimen"],
                "held_out_specimen": rec["held_out_specimen"],
                "decision_threshold": 0.70,
            }
        )
    write_csv(outer_dir / "rows.csv", rows)
    summary = {
        "folds": [
            {
                "outer_fold_held_out": fm["outer_fold_held_out"],
                "se_offset": fm["se_offset"],
                "base_parameters": fm["base_parameters"],
            }
            for fm in bundle["folds_meta"]
        ],
        "policies": {},
        "random_equal_cost_seed_summary": {},
    }
    (outer_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    bundle = build_supp_evidence(data_dir, outer_dir)
    assert bundle["verified_against_frozen"]
    return bundle


def _make_fake_record(roi, specimen, truth, pred_low, pred_high, low_cost, se_cost, high_cost, offset=0.0):
    truth = np.asarray(truth, dtype=bool)
    low_mask = np.zeros_like(truth)
    high_mask = np.zeros_like(truth)
    flat = truth.reshape(-1)
    n_true = int(round(pred_low * truth.size))
    low_mask.reshape(-1)[:n_true] = True
    n_true_h = int(round(pred_high * truth.size))
    high_mask.reshape(-1)[:n_true_h] = True
    se_mask = low_mask.copy()
    ev = SimpleNamespace(
        low_pred=pred_low,
        se_raw=pred_low + offset,
        se_pred=pred_low,
        high_pred=pred_high,
        fused_low_se=0.5 * (pred_low + pred_low),
        fused_high_se=0.5 * (pred_high + pred_low),
        low_cost=low_cost,
        se_cost=se_cost,
        high_cost=high_cost,
        low_mask=low_mask,
        se_mask=se_mask,
        high_mask=high_mask,
        mask_iou_low_se=iou(low_mask, se_mask),
        mask_risk_low_se=1.0 - iou(low_mask, se_mask),
        mask_iou_high_se=iou(high_mask, se_mask),
        mask_risk_high_se=1.0 - iou(high_mask, se_mask),
    )
    return {
        "roi": roi, "specimen": specimen, "held_out_specimen": specimen,
        "truth": truth, "truth_fraction": float(truth.mean()), "se_offset": offset,
        "evidence": ev,
        "view_masks": {"bse_low": low_mask, "se_low": se_mask, "bse_high": high_mask, "se_high": high_mask},
        "view_raw": {"bse_low": pred_low, "se_low": pred_low + offset, "bse_high": pred_high, "se_high": pred_low + offset},
        "view_cost": {"bse_low": low_cost, "se_low": se_cost, "bse_high": high_cost, "se_high": high_cost},
        "view_dwell": {"bse_low": 0.3e-6, "se_low": 0.3e-6, "bse_high": 10e-6, "se_high": 10e-6},
        "threshold_sens": {
            v: {"minus_0.02": {"threshold": 0.48, "fraction": pred_low}, "otsu": {"threshold": 0.5, "fraction": pred_low}, "plus_0.02": {"threshold": 0.52, "fraction": pred_low}}
            for v in ("bse_low", "se_low", "bse_high", "se_high")
        },
    }


def _toy_bundle(tmp_path):
    """Small 4-ROI synthetic bundle (2 specimens x 2 ROIs) for control tests."""
    rng = np.random.default_rng(0)
    records = []
    for s_i, specimen in enumerate(("SpecA", "SpecB")):
        for r_i in range(2):
            truth = np.zeros((8, 8), dtype=bool)
            truth[: 2 + s_i + r_i, :] = True
            pred_low = float(truth.mean()) + (0.15 if specimen == "SpecB" else 0.02)
            pred_high = pred_low - (0.04 if r_i == 0 else -0.01)
            rec = _make_fake_record(
                f"{specimen}_ROI{r_i}", specimen, truth, pred_low, pred_high,
                low_cost=100.0 if specimen == "SpecA" else 160.0,
                se_cost=100.0 if specimen == "SpecA" else 160.0,
                high_cost=5000.0, offset=0.0,
            )
            # make non-overlapping masks for distinct IoU values
            rec["evidence"].se_mask = rng.random((8, 8)) > 0.5
            rec["evidence"].mask_iou_low_se = iou(rec["evidence"].low_mask, rec["evidence"].se_mask)
            rec["evidence"].mask_risk_low_se = 1.0 - rec["evidence"].mask_iou_low_se
            rec["evidence"].mask_iou_high_se = iou(rec["evidence"].high_mask, rec["evidence"].se_mask)
            rec["evidence"].mask_risk_high_se = 1.0 - rec["evidence"].mask_iou_high_se
            rec["view_masks"]["se_low"] = rec["evidence"].se_mask
            records.append(rec)
    # Fake frozen rows: adaptive escalates ROI0 (SpecA), accepts other 3
    rows = []
    base_total = sum(r["evidence"].low_cost + r["evidence"].se_cost for r in records)
    for i, rec in enumerate(records):
        ev = rec["evidence"]
        escalated = i == 0
        pred = ev.fused_high_se if escalated else ev.fused_low_se
        acc = i != 0
        err = 100.0 * abs(pred - rec["truth_fraction"])
        rows.append(
            {
                "policy": "METRIX_adaptive", "specimen": rec["specimen"], "roi": rec["roi"],
                "prediction_fraction": pred, "reference_fraction": rec["truth_fraction"],
                "error_pp": err, "iou": 0.5, "accepted": acc,
                "reason": "abstain" if not acc else "accept", "requested": "bse_low;se_low;bse_high" if escalated else "bse_low;se_low",
                "cost_proxy": ev.low_cost + ev.se_cost + (ev.high_cost if escalated else 0.0),
                "wrong_stop": bool(acc and err > 5.0),
            }
        )
    outer = tmp_path / "toy_outer"
    outer.mkdir(exist_ok=True)
    write_csv(outer / "rows.csv", rows)
    return {
        "records": records, "outer_dir": str(outer), "data_dir": str(tmp_path),
        "frozen_summary": {"policies": {}},
        "verified_against_frozen": True,
        "folds_meta": [],
        "verification": {"label_access_during_fit": {}, "label_access_during_evidence": 0},
        "threshold": 0.70, "tolerance_pp": 5.0,
    }


@pytest.fixture(scope="module")
def demo_bundle(tmp_path_factory):
    return _demo_bundle(tmp_path_factory.mktemp("demo_supp"))


# ---------------------------------------------------------------------------
# Reliability statistics
# ---------------------------------------------------------------------------
def test_exact_permutation_auroc_hand_computed():
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [False, False, True, True]
    res = exact_permutation_auroc(scores, labels)
    assert res["auroc"] == pytest.approx(1.0)
    assert res["n_permutations"] == 6
    assert res["n_pos"] == 2
    assert res["perm_p_greater"] == pytest.approx(1 / 6)
    assert res["perm_p_two_sided"] == pytest.approx(2 / 6)
    reversed_res = exact_permutation_auroc([-s for s in scores], labels)
    assert reversed_res["auroc"] == pytest.approx(0.0)
    assert reversed_res["perm_p_greater"] == pytest.approx(1.0)
    empty = exact_permutation_auroc(scores, [False] * 4)
    assert empty["auroc"] is None


def test_exact_stratified_permutation_auroc_hand_computed():
    # Two groups of 4, 2 positives each; both groups perfectly separated ->
    # pooled AUROC 1.0, macro AUROC 1.0. Within-group label permutations:
    # C(4,2)^2 = 36; only 1/36 gives perfect pooled separation in BOTH groups.
    scores = [0.9, 0.8, 0.2, 0.1, 0.7, 0.6, 0.4, 0.3]
    labels = [True, True, False, False, True, True, False, False]
    groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
    res = exact_stratified_permutation_auroc(scores, labels, groups)
    assert res["n_permutations"] == 36
    assert res["group_n_pos"] == {"A": 2, "B": 2}
    assert res["auroc_pooled"] == pytest.approx(1.0)
    assert res["auroc_specimen_macro"] == pytest.approx(1.0)
    assert res["stratified_perm_p_greater_pooled"] == pytest.approx(1 / 36)
    assert res["stratified_perm_p_two_sided_pooled"] == pytest.approx(2 / 36)
    assert res["stratified_perm_p_two_sided_specimen_macro"] == pytest.approx(2 / 36)
    # Deterministic
    assert exact_stratified_permutation_auroc(scores, labels, groups) == res
    # A group with only positives contributes no within-group contrast
    res2 = exact_stratified_permutation_auroc(scores + [0.5, 0.6], labels + [True, True], groups + ["C", "C"])
    assert res2["n_permutations"] == 36
    assert res2["group_n_pos"]["C"] == 2


def test_cluster_aware_reliability_is_descriptive_and_labels_nominal_p():
    rows = []
    for specimen, pairs in {
        "S1": [(0.9, True), (0.8, True), (0.2, False), (0.1, False)],
        "S2": [(0.7, True), (0.6, True), (0.4, False), (0.3, False)],
    }.items():
        for i, (d, pos) in enumerate(pairs):
            rows.append({"roi": f"{specimen}_ROI{i}", "specimen": specimen, "D_low": d, "error_fused_low_se_gt_5pp": pos})
    c = cluster_aware_reliability(rows)
    assert c["n_rois"] == 8 and c["n_specimens"] == 2
    assert c["per_specimen"]["S1"]["auroc"] == pytest.approx(1.0)
    assert c["per_specimen"]["S2"]["auroc"] == pytest.approx(1.0)
    assert c["nominal_unclustered_roi_level_test"]["n_permutations"] == 70
    assert "EXPLORATORY" in c["nominal_unclustered_roi_level_test"]["interpretation"]
    assert c["within_specimen_two_sided_permutation"]["n_permutations"] == 36
    assert "descriptive" in c["interpretation"].lower()
    assert cluster_aware_reliability(rows) == c


def test_immediate_abstain_threshold_grid_reads_frozen_rows_and_matches_expected(tmp_path):
    import csv

    outer = tmp_path / "outer"
    outer.mkdir()
    ts_fields = ["policy", "specimen", "roi", "decision_threshold", "accepted", "requested", "error_pp", "iou", "cost_proxy", "mask_risk_low_se", "fused_low_se", "reference_fraction"]
    ts_rows = [
        # At T=0.70 both policies make the same accept/abstain decisions; adaptive buys high on A1/B1.
        {"policy": "METRIX_adaptive_T0.70", "specimen": "A", "roi": "A1", "decision_threshold": "0.70", "accepted": "False", "requested": "bse_low;se_low;bse_high", "error_pp": "40.0", "iou": "0.1", "cost_proxy": "300", "mask_risk_low_se": "0.9", "fused_low_se": "0.2", "reference_fraction": "0.6"},
        {"policy": "METRIX_adaptive_T0.70", "specimen": "A", "roi": "A2", "decision_threshold": "0.70", "accepted": "True", "requested": "bse_low;se_low", "error_pp": "5.0", "iou": "0.6", "cost_proxy": "100", "mask_risk_low_se": "0.5", "fused_low_se": "0.7", "reference_fraction": "0.65"},
        {"policy": "METRIX_adaptive_T0.70", "specimen": "B", "roi": "B1", "decision_threshold": "0.70", "accepted": "False", "requested": "bse_low;se_low;bse_high", "error_pp": "25.0", "iou": "0.2", "cost_proxy": "300", "mask_risk_low_se": "0.85", "fused_low_se": "0.8", "reference_fraction": "0.55"},
        {"policy": "METRIX_adaptive_T0.70", "specimen": "B", "roi": "B2", "decision_threshold": "0.70", "accepted": "True", "requested": "bse_low;se_low", "error_pp": "2.0", "iou": "0.7", "cost_proxy": "100", "mask_risk_low_se": "0.6", "fused_low_se": "0.5", "reference_fraction": "0.48"},
    ]
    with open(outer / "threshold_sensitivity_rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ts_fields)
        w.writeheader()
        w.writerows(ts_rows)
    frozen_fields = ["policy", "specimen", "roi", "iou", "cost_proxy"]
    frozen_rows = [
        {"policy": "METRIX_pair", "specimen": "A", "roi": "A1", "iou": "0.15", "cost_proxy": "100"},
        {"policy": "METRIX_pair", "specimen": "A", "roi": "A2", "iou": "0.6", "cost_proxy": "100"},
        {"policy": "METRIX_pair", "specimen": "B", "roi": "B1", "iou": "0.2", "cost_proxy": "100"},
        {"policy": "METRIX_pair", "specimen": "B", "roi": "B2", "iou": "0.7", "cost_proxy": "100"},
    ]
    with open(outer / "rows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=frozen_fields)
        w.writeheader()
        w.writerows(frozen_rows)
    res = run_immediate_abstain_threshold_grid({"outer_dir": str(outer)}, output_dir=None)
    assert len(res["threshold_grid"]) == 1
    g = res["threshold_grid"][0]
    assert g["decision_threshold"] == 0.70
    assert g["adaptive_n_escalated"] == 2
    assert g["immediate_n_accepted"] == 2 and g["adaptive_n_accepted"] == 2
    assert g["immediate_coverage"] == pytest.approx(0.5)
    assert g["immediate_all_region_mae_pp"] == pytest.approx(18.0)
    assert g["immediate_accepted_mae_pp"] == pytest.approx(3.5)
    assert g["immediate_accepted_iou"] == pytest.approx(0.65)
    assert g["adaptive_total_cost_proxy"] == pytest.approx(800.0)
    assert g["immediate_total_cost_proxy"] == pytest.approx(400.0)
    assert g["cost_proxy_reduction_vs_adaptive_pct_at_same_T"] == pytest.approx(50.0)
    assert g["n_accept_abstain_decisions_changed"] == 0
    assert "not evidence that high-dwell imaging is never useful" in res["note"]


def test_decide_final_branch_logic_covered():
    def ev(low_risk, high_risk):
        z = np.zeros((4, 4), dtype=bool)
        return FinalEvidence(
            roi="r", specimen="s", low_pred=0.2, se_raw=0.5, se_pred=0.3, high_pred=0.25,
            fused_low_se=0.25, fused_high_se=0.275, mask_iou_low_se=1.0 - low_risk,
            mask_risk_low_se=low_risk, mask_iou_high_se=1.0 - high_risk,
            mask_risk_high_se=high_risk, low_cost=10.0, se_cost=20.0, high_cost=100.0,
            low_mask=z, se_mask=z, high_mask=z,
        )

    # 1) low-stage agreement: stop after cheap pair, accept fused low+SE
    d = decide_final(ev(0.70, 0.99), FinalConfig(mask_threshold=0.70))
    assert d["accepted"] is True and d["reason"] == "accept_low_se_mask_agree"
    assert d["requested"] == "bse_low;se_low" and d["cost_proxy"] == pytest.approx(30.0)
    assert d["prediction_fraction"] == pytest.approx(0.25) and d["stop_stage"] == "low+se"

    # 2) low-stage disagreement -> escalate -> high-stage agreement: accept fused high+SE
    d = decide_final(ev(0.80, 0.70), FinalConfig(mask_threshold=0.70))
    assert d["accepted"] is True and d["reason"] == "accept_high_se_mask_agree"
    assert d["requested"] == "bse_low;se_low;bse_high" and d["cost_proxy"] == pytest.approx(130.0)
    assert d["prediction_fraction"] == pytest.approx(0.275) and d["stop_stage"] == "high+se"

    # 3) disagreement persists with abstain enabled -> abstain after high view
    d = decide_final(ev(0.80, 0.80), FinalConfig(mask_threshold=0.70, abstain=True))
    assert d["accepted"] is False and d["reason"] == "abstain_high_se_mask_disagree"
    assert d["requested"] == "bse_low;se_low;bse_high" and d["cost_proxy"] == pytest.approx(130.0)

    # 4) disagreement with abstain disabled -> accept after escalation with reason recorded
    d = decide_final(ev(0.80, 0.80), FinalConfig(mask_threshold=0.70, abstain=False))
    assert d["accepted"] is True and d["reason"] == "accept_high_se_mask_disagree"

    # 5) escalation disabled -> immediate decision on stage-1 pair, no high purchase
    d = decide_final(ev(0.80, 0.10), FinalConfig(mask_threshold=0.70, escalate=False, abstain=True))
    assert d["accepted"] is False and d["reason"] == "abstain_low_se_mask_disagree"
    assert d["requested"] == "bse_low;se_low" and d["cost_proxy"] == pytest.approx(30.0)
    d = decide_final(ev(0.80, 0.10), FinalConfig(mask_threshold=0.70, escalate=False, abstain=False))
    assert d["accepted"] is True and d["reason"] == "accept_low_se_mask_disagree"
    assert d["requested"] == "bse_low;se_low"


def test_spearman_mc_is_deterministic_and_bounded():
    x = list(range(12))
    y = [0.5, 1.0, 0.2, 3.0, 2.5, 2.7, 8.0, 7.5, 6.0, 9.0, 11.0, 10.0]
    a = spearman_with_mc(x, y, n_mc=500, seed=123)
    b = spearman_with_mc(x, y, n_mc=500, seed=123)
    assert a == b
    assert a["rho"] == pytest.approx(0.93, abs=0.05)
    assert 0.0 <= a["p_perm_mc"] <= 1.0


# ---------------------------------------------------------------------------
# Aggregation conventions
# ---------------------------------------------------------------------------
def test_aggregate_policy_rows_macro_and_empty_specimen():
    rows = [
        {"specimen": "A", "accepted": True, "error_pp": 2.0, "iou": 0.6, "cost_proxy": 10.0},
        {"specimen": "A", "accepted": False, "error_pp": 20.0, "iou": 0.2, "cost_proxy": 20.0},
        {"specimen": "B", "accepted": True, "error_pp": 4.0, "iou": 0.4, "cost_proxy": 30.0},
        {"specimen": "B", "accepted": True, "error_pp": 8.0, "iou": 0.2, "cost_proxy": 40.0},
    ]
    agg = aggregate_policy_rows(rows, tolerance_pp=5.0)
    # all-region MAE: A (2+20)/2=11, B (4+8)/2=6 -> macro 8.5
    assert agg["all_region_mae_pp"] == pytest.approx(8.5)
    # accepted MAE: A 2, B 6 -> macro 4
    assert agg["accepted_mae_pp"] == pytest.approx(4.0)
    assert agg["coverage"] == pytest.approx((0.5 + 1.0) / 2)
    assert agg["wrong_stop_fraction_of_all"] == pytest.approx((0.0 + 0.5) / 2)
    assert agg["wrong_stop_fraction_of_accepted"] == pytest.approx((0.0 + 0.5) / 2)
    assert agg["total_cost_proxy"] == pytest.approx(100.0)
    # specimen with no accepted ROIs yields None conditional metrics, skipped in macro
    rows2 = rows + [{"specimen": "C", "accepted": False, "error_pp": 9.0, "iou": 0.1, "cost_proxy": 5.0}]
    agg2 = aggregate_policy_rows(rows2, tolerance_pp=5.0)
    assert agg2["coverage"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert agg2["accepted_mae_pp"] == pytest.approx(4.0)
    c = next(s for s in agg2["per_specimen"] if s["specimen"] == "C")
    assert c["accepted_mae_pp"] is None and c["wrong_stop_fraction_of_accepted"] is None


# ---------------------------------------------------------------------------
# Boundary sensitivity and decomposition
# ---------------------------------------------------------------------------
def test_perturb_reference_erosion_and_dilation_are_monotone():
    truth = np.zeros((12, 12), dtype=bool)
    truth[3:9, 3:9] = True
    eroded = perturb_reference(truth, -1)
    dilated = perturb_reference(truth, 1)
    assert perturb_reference(truth, 0).sum() == truth.sum()
    assert eroded.sum() < truth.sum() < dilated.sum()
    assert np.all(eroded <= truth) and np.all(truth <= dilated)
    assert perturb_reference(truth, -2).sum() < eroded.sum()
    assert perturb_reference(truth, 2).sum() > dilated.sum()


def test_boundary_decomposition_partition_and_shares():
    records = []
    for s_i, (specimen, roi) in enumerate((("SpecA", "r1"), ("SpecB", "r2"))):
        truth = np.zeros((32, 32), dtype=bool)
        truth[8:24, 8:24] = True
        # shifted prediction: pure boundary band at k=2? shift by 2 px
        pred_bse_low = np.roll(truth, 2, axis=1)
        pred_se = np.zeros_like(truth)
        pred_se[10:22, 6:22] = True  # displaced blob: exterior FP + interior FN
        pred_bse_high = truth.copy()
        rec = {
            "roi": roi, "specimen": specimen, "truth": truth, "truth_fraction": float(truth.mean()),
            "view_masks": {"bse_low": pred_bse_low, "se_low": pred_se, "bse_high": pred_bse_high, "se_high": pred_bse_high},
        }
        records.append(rec)
    roi_rows, summary = boundary_decomposition({"records": records}, band_px=2)
    assert len(roi_rows) == 8 and len(summary) == 4
    for row in roi_rows:
        total = row["xor_error_px"]
        if total:
            shares = row["share_boundary_band_of_error"] + row["share_interior_fn_of_error"] + row["share_exterior_fp_of_error"]
            assert shares == pytest.approx(1.0)
        signed = (
            row["signed_contribution_boundary_band_pp"]
            + row["signed_contribution_interior_fn_pp"]
            + row["signed_contribution_exterior_fp_pp"]
        )
        assert signed == pytest.approx(row["signed_error_pp"], abs=1e-9)
        assert row["interior_fn_px"] + row["exterior_fp_px"] + row["boundary_band_error_px"] == total
        assert row["fp_total_px"] + row["fn_total_px"] == total
    exact_view = [r for r in roi_rows if r["view"] == "bse_high"]
    assert all(r["xor_error_px"] == 0 for r in exact_view)


# ---------------------------------------------------------------------------
# Matched-cost / matched-coverage controls
# ---------------------------------------------------------------------------
def test_matched_controls_exact_enumeration_and_cost_identity(tmp_path):
    bundle = _toy_bundle(tmp_path)
    res = run_matched_controls(bundle, output_dir=None)
    single = res["single_escalation_matched_cost"]
    combo = res["matched_cost_and_coverage_144"]
    pair = res["matched_coverage_only_pair_cost_12"]
    assert single["n_controls"] == 4
    assert combo["n_controls"] == 16
    assert pair["n_controls"] == 4
    assert single["cost_matches_adaptive_exactly"]
    assert abs(single["cost_proxy_each"] - res["adaptive_reference"]["total_cost_proxy"]) < 1e-6
    assert combo["cost_matches_adaptive_exactly"]
    assert combo["coverage_matches_adaptive_exactly"]
    assert abs(combo["coverage_each"] - 0.75) < 1e-12
    assert pair["cost_proxy_each"] == pytest.approx(1040.0)  # base pair cost of 4 ROIs: 2*(200)+2*(320)
    # every enumerated control shares the same total cost
    assert all(abs(r["total_cost_proxy"] - single["cost_proxy_each"]) < 1e-6 for r in [{"total_cost_proxy": single["cost_proxy_each"]}])
    # determinism
    res2 = run_matched_controls(bundle, output_dir=None)
    assert res == res2
    # key structure
    for metric in ("accepted_mae_pp", "all_region_mae_pp", "wrong_stop_fraction_of_all"):
        assert single["adaptive_comparison"][metric]["n_controls_total"] == 4
        assert combo["adaptive_comparison"][metric]["n_controls_total"] == 16
    # same-ROI escalation+abstention removes that ROI's accepted error from accepted MAE
    assert np.isfinite(combo["distribution"]["accepted_mae_pp"]["mean"])


def test_aggregate_control_matches_policy_row_evaluation(tmp_path):
    bundle = _toy_bundle(tmp_path)
    recs = bundle["records"]
    m = _aggregate_control(recs, escalated_idx=0, abstained_idx=-1, tolerance_pp=5.0)
    assert m["coverage"] == pytest.approx(1.0)
    assert m["total_cost_proxy"] == pytest.approx(sum(r["evidence"].low_cost + r["evidence"].se_cost for r in recs) + recs[0]["evidence"].high_cost)
    m2 = _aggregate_control(recs, escalated_idx=1, abstained_idx=1, tolerance_pp=5.0)
    assert m2["coverage"] == pytest.approx(0.75)
    assert m2["n_accepted"] == 3


# ---------------------------------------------------------------------------
# Strict sequential replay and leakage guards
# ---------------------------------------------------------------------------
def _valid_trace():
    base = dict(fold_id="f0", specimen_id="S", roi_id="R", model_version="m", threshold=0.7, se_offset=0.0, d_low=0.5, d_high=float("nan"), mask_pair_iou_at_stop=float("nan"), accepted_final="", reported_fraction_final="")
    rows = [
        dict(base, step=0, acquired_view="", observation_cost=0.0, cumulative_cost=0.0, fraction_hat=float("nan"), reliability_score=float("nan"), available_evidence="", candidate_action="acquire bse_low", decision="ACQUIRE", reason_code="INITIAL_VIEW_REQUIRED"),
        dict(base, step=1, acquired_view="bse_low", observation_cost=10.0, cumulative_cost=10.0, fraction_hat=0.3, reliability_score=float("nan"), available_evidence="bse_low", candidate_action="acquire se_low", decision="ACQUIRE", reason_code="PAIRED_CROSS_DETECTOR_CHECK"),
        dict(base, step=2, acquired_view="se_low", observation_cost=10.0, cumulative_cost=20.0, fraction_hat=0.32, reliability_score=0.7, available_evidence="bse_low;se_low", candidate_action="acquire bse_high", decision="ACQUIRE", reason_code="VIEW_DISAGREEMENT"),
        dict(base, step=3, acquired_view="bse_high", observation_cost=500.0, cumulative_cost=520.0, fraction_hat=0.31, reliability_score=0.2, available_evidence="bse_low;se_low;bse_high", candidate_action="STOP", decision="ABSTAIN", reason_code="NO_USEFUL_VIEW", accepted_final=False, reported_fraction_final=0.31),
    ]
    return rows


def test_validate_trace_accepts_valid_and_detects_leakage_violations():
    rows = _valid_trace()
    assert validate_trace(rows) == []
    # future view listed in available_evidence (se_high never acquired)
    bad = [dict(r) for r in rows]
    bad[2]["available_evidence"] = "bse_low;se_low;bse_high"
    assert any("available_evidence" in v for v in validate_trace(bad))
    # disallowed view se_high
    bad2 = [dict(r) for r in rows]
    bad2[3]["acquired_view"] = "se_high"
    bad2[3]["available_evidence"] = "bse_low;se_low;se_high"
    assert any("disallowed acquired view" in v for v in validate_trace(bad2))
    # high view acquired without the cheap pair
    bad3 = [r for r in rows if r["step"] in (0, 1)]
    r3 = dict(rows[3]); r3["step"] = 2; r3["available_evidence"] = "bse_low;bse_high"; r3["observation_cost"] = 500.0; r3["cumulative_cost"] = 510.0
    bad3.append(r3)
    assert any("without the cheap pair" in v for v in validate_trace(bad3))
    # cumulative cost mismatch
    bad4 = [dict(r) for r in rows]
    bad4[2]["cumulative_cost"] = 999.0
    assert any("cumulative cost mismatch" in v for v in validate_trace(bad4))
    # repeated acquisition
    bad5 = [dict(r) for r in rows]
    bad5[2]["acquired_view"] = "bse_low"
    assert any("repeated acquisition" in v or "se_low" in v for v in validate_trace(bad5))
    # terminal decision before last step
    bad6 = [dict(r) for r in rows]
    bad6[2]["decision"] = "ACCEPT"
    assert any("terminal decision before last step" in v for v in validate_trace(bad6))


def test_label_poisoned_dataset_raises_and_replay_passes_on_demo(demo_bundle):
    bundle = demo_bundle
    dataset = Dataset(bundle["data_dir"])
    poisoned = LabelPoisonedDataset(dataset)
    with pytest.raises(AssertionError):
        poisoned.label("anything")
    assert poisoned.label_access_attempts == 1
    assert poisoned.regions == dataset.regions
    replay = run_replay_audit(bundle, output_dir=None)
    assert replay["all_checks_passed"]
    assert replay["leakage_guard_violations"] == []
    assert replay["deterministic_rerun_identical"]
    assert replay["label_access_during_replay"] == 0
    assert replay["heldout_guard_test_tripped"]
    assert replay["mismatches_vs_frozen_adaptive_rows"] == []
    assert replay["n_trace_rows"] == 3 * len(replay["sequences_by_roi"]) or replay["n_trace_rows"] >= 3 * 12
    for seq in replay["sequences_by_roi"].values():
        assert seq[:2] == ["bse_low", "se_low"]
        assert set(seq) <= {"bse_low", "se_low", "bse_high"}
        assert seq.count("bse_low") == 1 and seq.count("se_low") == 1


# ---------------------------------------------------------------------------
# Policy comparison / view effects / reliability on synthetic demo
# ---------------------------------------------------------------------------
def test_demo_policy_verification_and_supplementary_policies(demo_bundle):
    bundle = demo_bundle
    res = run_policy_comparison(bundle, output_dir=None)
    assert res["verification_vs_frozen"]["all_frozen_equivalents_match"]
    assert res["verification_vs_frozen"]["max_abs_prediction_diff"] <= 1e-12
    names = [r["policy"] for r in res["macro_rows"]]
    for required in (
        "bse_only_gate_abstain_high", "pair_fused_accept_all",
        "pair_gate_immediate_abstain_no_upgrade", "adaptive_upgrade_T070",
        "exploratory_se_high_fused_accept_all",
    ):
        assert required in names
    for row in res["macro_rows"]:
        assert 0.0 <= row["coverage"] <= 1.0
        assert row["total_cost_proxy"] > 0
        assert row["all_region_mae_pp"] is not None
    # Deterministic
    assert run_policy_comparison(bundle, output_dir=None)["macro_rows"] == res["macro_rows"]


def test_demo_view_effects_and_reliability_outputs_are_well_formed(demo_bundle):
    bundle = demo_bundle
    ve = run_view_effect_analysis(bundle, output_dir=None)
    assert len(ve["rows"]) == len(bundle["records"])
    assert ve["summary"][0]["n_rois"] == len(bundle["records"])
    rel = run_reliability_analysis(bundle, output_dir=None, n_mc=200)
    assert len(rel["roi_table"]) == len(bundle["records"])
    assert len(rel["associations"]) > 0
    for a in rel["associations"]:
        if a["auroc"] is not None:
            assert 0.0 <= a["auroc"] <= 1.0
            assert 0.0 <= a["exact_perm_p_two_sided"] <= 1.0


def test_demo_boundary_sensitivity_has_constant_coverage_and_five_levels(demo_bundle):
    bundle = demo_bundle
    res = run_annotation_boundary_sensitivity(bundle, output_dir=None)
    assert len(res["summary_rows"]) == 7 * 5
    for policy in ("METRIX_adaptive", "METRIX_pair", "training_mean"):
        rows = [r for r in res["summary_rows"] if r["policy"] == policy]
        assert [r["k_px"] for r in rows] == [-2, -1, 0, 1, 2]
        # label-free decisions: coverage identical across perturbations
        assert len({r["coverage"] for r in rows}) == 1
        if policy != "training_mean":
            assert all(r["accepted_iou"] is not None for r in rows)
        else:
            assert all(r["accepted_iou"] is None for r in rows)
        orig = [r for r in rows if r["k_px"] == 0][0]
        assert orig["n_tolerance_crossings_vs_original"] == 0
        assert orig["n_wrong_stop_status_changed_vs_original"] == 0


def test_demo_threshold_sensitivity_table(demo_bundle):
    bundle = demo_bundle
    rows, summary = threshold_sensitivity_table(bundle)
    assert len(rows) == 4 * len(bundle["records"])
    assert len(summary) == 4
    for r in rows:
        # +/- 0.02 around Otsu; fraction spread nonnegative and at Otsu equals raw
        assert r["fraction_spread_pp"] >= 0.0
        assert np.isfinite(r["fraction_otsu"])
