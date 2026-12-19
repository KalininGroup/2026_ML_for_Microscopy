"""Shared helpers for METRIX supplementary / post-hoc analyses (Session 01).

These helpers RE-DERIVE the frozen METRIX v1 fold models with the same
training-only guarded label access as ``scripts/run_outer.py`` (the frozen
modules are imported, never modified), collect per-view masks/fractions and
assert that every derived number matches the frozen outer ``rows.csv`` before
any supplementary analysis runs.

Nothing in this module changes the frozen v1 procedure or writes into
``results/v1_outer`` / ``results/v1_inner``.  All outputs are supplementary
and retrospective because the outer test was previously exposed
(``scripts/diagnose_views.py``).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import Dataset, iou, normalize, otsu
from .v1 import NormalizedStore, view_cost as compute_view_cost
from .v1_final import (
    VIEWS,
    FinalConfig,
    decide_final,
    evaluate_final_decision,
    fit_final_v1,
    fixed_high_decision,
    fixed_low_decision,
    pair_fusion_decision,
)

SUPP_VERSION = "METRIX-supplementary-1.0"
DEFAULT_TOLERANCE_PP = 5.0
DEFAULT_THRESHOLD = 0.70
NITAL_OUTLIER_ROI = "AsCast_Detail_Nital"  # single escalated ROI (Nital-etched Detail)
OUTER_EXPOSURE_NOTE = (
    "Outer test previously exposed (scripts/diagnose_views.py printed evaluator-only "
    "outer predictions/labels for all 12 ROIs); supplementary analyses are post-hoc "
    "and retrospective, not independent confirmation."
)


# ---------------------------------------------------------------------------
# Small deterministic IO helpers
# ---------------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(value):
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _clean(row.get(k, "")) for k in fieldnames})
    return path


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(value):
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Not JSON serializable: {type(value)}")

    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=default) + "\n",
        encoding="utf-8",
    )
    return path


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# Independent re-implementation of the two decision helpers that live in
# scripts/run_outer.py (not in the package) -- used as a cross-check.
# ---------------------------------------------------------------------------
def high_pair_decision_supp(evidence):
    return {
        "prediction_fraction": evidence.fused_high_se,
        "mask_view": "high",
        "accepted": True,
        "reason": "high_pair_always_accept",
        "requested": "bse_low;se_low;bse_high",
        "cost_proxy": float(evidence.low_cost + evidence.se_cost + evidence.high_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_high_se,
        "reliability_score": 1.0 - evidence.mask_risk_high_se,
        "stop_stage": "high+se",
    }


def se_calibrated_decision_supp(evidence):
    return {
        "prediction_fraction": evidence.se_pred,
        "mask_view": "se",
        "accepted": True,
        "reason": "se_calibrated_only",
        "requested": "bse_low;se_low",
        "cost_proxy": float(evidence.low_cost + evidence.se_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
        "reliability_score": 1.0 - evidence.mask_risk_low_se,
        "stop_stage": "low+se",
    }


def quality_gate_abstain_decision_supp(evidence):
    """Starter-style conservative abstention on the pair (no high upgrade).

    Abstains when the low+SE mask disagreement exceeds T; prediction stays the
    stage-1 fused fraction.  Uses the same frozen T=0.70 for comparability and
    acquires only the cheap pair (no escalation).  Supplementary only.
    """
    iou_low_se = evidence.mask_iou_low_se
    agrees = evidence.mask_risk_low_se <= DEFAULT_THRESHOLD
    return {
        "prediction_fraction": evidence.fused_low_se,
        "mask_view": "low",
        "accepted": bool(agrees),
        "reason": "supp_accept_pair_gate" if agrees else "supp_abstain_pair_gate_no_upgrade",
        "requested": "bse_low;se_low",
        "cost_proxy": float(evidence.low_cost + evidence.se_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
        "reliability_score": 1.0 - evidence.mask_risk_low_se,
        "stop_stage": "low+se",
        "supp_iou_low_se": float(iou_low_se),
    }


def bse_only_gate_decision_supp(evidence, threshold=DEFAULT_THRESHOLD, aggregate="high"):
    """BSE-only sequential comparator: bse_low -> bse_high, no SE acquired.

    Gate signal is disagreement between the two BSE masks:
    ``D_bse = 1 - IoU(bse_low_mask, bse_high_mask)``.  If ``D_bse <= T`` the
    region is accepted with the raw ``bse_high`` fraction (or the mean of the
    raw low/high BSE fractions when ``aggregate='mean'``); otherwise it is
    abstained while still reporting the same final estimate.  Cost is
    ``bse_low + bse_high`` (same views as fixed_high).  Supplementary only.
    """
    d_bse = 1.0 - float(iou(evidence.low_mask, evidence.high_mask))
    agrees = d_bse <= threshold
    if aggregate == "high":
        prediction = float(evidence.high_pred)
        reason_accept = "supp_bse_only_gate_accept_high"
    elif aggregate == "mean":
        prediction = 0.5 * float(evidence.low_pred + evidence.high_pred)
        reason_accept = "supp_bse_only_gate_accept_mean_low_high"
    else:
        raise ValueError("aggregate must be 'high' or 'mean'")
    return {
        "prediction_fraction": prediction,
        "mask_view": "high",
        "accepted": bool(agrees),
        "reason": reason_accept if agrees else "supp_bse_only_gate_abstain",
        "requested": "bse_low;bse_high",
        "cost_proxy": float(evidence.low_cost + evidence.high_cost),
        "risk_at_stop_pp": 100.0 * d_bse,
        "reliability_score": 1.0 - d_bse,
        "stop_stage": "high",
        "supp_d_bse_low_high": d_bse,
    }


def se_high_fused_decision_supp(evidence, se_high_raw, se_offset):
    """Exploratory fixed-acquisition comparator using the unused se_high view.

    Acquires all four starter views and reports the mean of raw ``bse_high``
    and additive-offset-calibrated ``se_high`` (offset from the frozen SE-low
    calibration; applying the SE-low offset to SE-high is an explicit
    assumption, not a frozen-v1 fitted parameter).  Always accepts.  Charges
    ``bse_low + se_low + bse_high + se_high``.  Supplementary only.
    """
    se_high_cal = float(np.clip(float(se_high_raw) + float(se_offset), 0.0, 1.0))
    # se_high cost equals high dwell * pixels = evidence.high_cost for the starter crop
    return {
        "prediction_fraction": 0.5 * (float(evidence.high_pred) + se_high_cal),
        "mask_view": "high",
        "accepted": True,
        "reason": "supp_se_high_fused_always_accept",
        "requested": "bse_low;se_low;bse_high;se_high",
        "cost_proxy": float(
            evidence.low_cost + evidence.se_cost + evidence.high_cost + evidence.high_cost
        ),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_high_se,
        "reliability_score": 1.0 - evidence.mask_risk_high_se,
        "stop_stage": "high+se_high",
    }


# ---------------------------------------------------------------------------
# Re-derivation of frozen fold evidence with training-only guards
# ---------------------------------------------------------------------------
def _close(a, b, tol=1e-9):
    if a is None and b in (None, ""):
        return True
    if b in ("", None):
        return a is None or (isinstance(a, float) and np.isnan(a))
    if isinstance(a, (bool, np.bool_)):
        return str(bool(a)) == str(b).strip()
    if isinstance(a, (int, float, np.floating, np.integer)):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    return str(a) == str(b)


FROZEN_POLICY_FUNCS = {
    "METRIX_adaptive": lambda ev, cfg: decide_final(ev, cfg),
    "METRIX_pair": lambda ev, cfg: pair_fusion_decision(ev),
    "METRIX_high_pair": lambda ev, cfg: high_pair_decision_supp(ev),
    "METRIX_fixed_low": lambda ev, cfg: fixed_low_decision(ev),
    "METRIX_fixed_high": lambda ev, cfg: fixed_high_decision(ev),
    "METRIX_se_calibrated": lambda ev, cfg: se_calibrated_decision_supp(ev),
}

COMPARE_FIELDS = (
    "prediction_fraction",
    "reference_fraction",
    "error_pp",
    "iou",
    "accepted",
    "reason",
    "requested",
    "cost_proxy",
    "risk_at_stop_pp",
    "reliability_score",
    "stop_stage",
    "wrong_stop",
    "low_pred",
    "se_raw",
    "se_pred",
    "high_pred",
    "fused_low_se",
    "fused_high_se",
    "mask_iou_low_se",
    "mask_risk_low_se",
    "mask_iou_high_se",
    "mask_risk_high_se",
)


def build_supp_evidence(data_dir="data/processed", outer_dir="results/v1_outer", threshold=DEFAULT_THRESHOLD):
    """Re-derive frozen-fold evidence, per-view masks and audit counters.

    Returns a dict with:
      records: one dict per outer ROI (12), including truth mask, per-view
               masks/fractions/costs/dwell/threshold-sensitivity and the frozen
               ``FinalEvidence`` object.
      folds_meta: recomputed offsets / base parameters / training means.
      verified_against_frozen: bool
      verification: dict of checks (max abs discrepancy, rows compared, ...)
      frozen_summary: parsed frozen summary.json
      outer_exposure_note, supp_version
    """
    data_dir = Path(data_dir)
    outer_dir = Path(outer_dir)
    dataset = Dataset(data_dir)
    store = NormalizedStore(dataset)
    config = FinalConfig(mask_threshold=threshold)

    frozen_rows_raw = read_csv(outer_dir / "rows.csv")
    frozen_by_key = {
        (r["policy"], r["roi"]): r for r in frozen_rows_raw
    }
    frozen_summary = json.loads((outer_dir / "summary.json").read_text(encoding="utf-8"))

    records = []
    folds_meta = []
    verification = {
        "rows_compared": 0,
        "field_mismatches": [],
        "max_abs_diff_by_field": {},
        "label_access_during_evidence": 0,
        "label_access_during_fit": {},
        "heldout_label_guard_tripped": False,
        "fold_offsets_match_frozen": [],
        "base_parameters_match_frozen": [],
    }

    for fold_index, (held_out, outer_train, outer_test) in enumerate(dataset.folds()):
        allowed_rois = {r["roi"] for r in outer_train}
        real_label = dataset.label
        fit_label_calls = []

        def guarded_label(roi, allowed=allowed_rois, loader=real_label, calls=fit_label_calls):
            calls.append(roi)
            if roi not in allowed:
                raise AssertionError(f"Outer-test label access attempted: {roi}")
            return loader(roi)

        model = fit_final_v1(outer_train, store, guarded_label, config)
        assert held_out not in model.training_specimens
        train_mean = float(
            np.mean([np.asarray(guarded_label(r["roi"]), dtype=bool).mean() for r in outer_train])
        )
        verification["label_access_during_fit"][held_out] = {
            "n_calls": len(fit_label_calls),
            "all_in_training_rois": all(roi in allowed_rois for roi in fit_label_calls),
            "rois": sorted(set(fit_label_calls)),
        }

        # Evidence extraction with a poisoned label function that increments a
        # counter / raises if any label is touched.
        evidence_label_calls = []

        def poison_label(roi, calls=evidence_label_calls):
            calls.append(roi)
            raise AssertionError(f"Label accessed during evidence extraction: {roi}")

        # model.evidence only uses `store`; the poisoned function is not passed.
        fold_records = []
        for region in outer_test:
            roi = region["roi"]
            evidence = model.evidence(region, store)
            if evidence_label_calls:
                raise AssertionError("Label accessed during evidence extraction")
            decisions = {
                name: fn(evidence, config)
                for name, fn in FROZEN_POLICY_FUNCS.items()
            }
            # Label-free per-view masks for all four starter views, including
            # se_high which is NOT part of frozen v1 (exploratory only).
            view_masks = {
                "bse_low": evidence.low_mask,
                "se_low": evidence.se_mask,
                "bse_high": evidence.high_mask,
                "se_high": model.base.predict_mask(store(roi, "se_high"), "se_high"),
            }
            view_raw = {v: float(np.asarray(m).mean()) for v, m in view_masks.items()}
            view_cost = {
                v: float(compute_view_cost(region, v))
                for v in ("bse_low", "se_low", "bse_high", "se_high")
            }
            view_dwell = {v: float(region["views"][v]["dwell_s"]) for v in view_masks}
            # Image-only Otsu-threshold sensitivity (+/- 0.02 normalized units).
            threshold_sens = {}
            for v in view_masks:
                img = store(roi, v)
                t = float(otsu(img))
                _, bright = model.base.parameters[v]
                th = {}
                for delta, label in ((-0.02, "minus_0.02"), (0.0, "otsu"), (0.02, "plus_0.02")):
                    above = img > (t + delta)
                    m = above if bright else ~above
                    th[label] = {"threshold": t + delta, "fraction": float(m.mean())}
                threshold_sens[v] = th
            fold_records.append(
                {
                    "region": region,
                    "evidence": evidence,
                    "decisions": decisions,
                    "view_masks": view_masks,
                    "view_raw": view_raw,
                    "view_cost": view_cost,
                    "view_dwell": view_dwell,
                    "threshold_sens": threshold_sens,
                }
            )

        # Evaluator-only label access starts here, after all decisions.
        for rec in fold_records:
            region = rec["region"]
            roi = region["roi"]
            evidence = rec["evidence"]
            truth = np.asarray(real_label(roi), dtype=bool)
            for policy_name, decision in rec["decisions"].items():
                row = evaluate_final_decision(
                    policy_name, evidence, decision, truth, DEFAULT_TOLERANCE_PP
                )
                frozen = frozen_by_key.get((policy_name, roi))
                if frozen is None:
                    verification["field_mismatches"].append(
                        {"policy": policy_name, "roi": roi, "field": "<row>", "note": "missing frozen row"}
                    )
                    continue
                verification["rows_compared"] += 1
                for field in COMPARE_FIELDS:
                    if field not in frozen:
                        continue
                    ok = _close(row.get(field), frozen[field])
                    if isinstance(row.get(field), (int, float, np.floating, np.integer)) and not isinstance(
                        row.get(field), (bool, np.bool_)
                    ):
                        try:
                            diff = abs(float(row[field]) - float(frozen[field]))
                        except (TypeError, ValueError):
                            diff = float("nan")
                        prev = verification["max_abs_diff_by_field"].get(field, 0.0)
                        verification["max_abs_diff_by_field"][field] = max(prev, diff)
                    if not ok:
                        verification["field_mismatches"].append(
                            {
                                "policy": policy_name,
                                "roi": roi,
                                "field": field,
                                "derived": row.get(field),
                                "frozen": frozen[field],
                            }
                        )
            records.append(
                {
                    "fold_id": f"outer_{fold_index}",
                    "fold_index": fold_index,
                    "held_out_specimen": held_out,
                    "specimen": region["specimen"],
                    "roi": roi,
                    "region": region,
                    "se_offset": float(model.se_offset),
                    "train_mean": train_mean,
                    "truth": truth,
                    "truth_fraction": float(truth.mean()),
                    "evidence": evidence,
                    "view_masks": rec["view_masks"],
                    "view_raw": rec["view_raw"],
                    "view_cost": rec["view_cost"],
                    "view_dwell": rec["view_dwell"],
                    "threshold_sens": rec["threshold_sens"],
                    "decisions": rec["decisions"],
                }
            )

        # Compare fold metadata with frozen summary.json.
        frozen_fold = next(
            (f for f in frozen_summary.get("folds", []) if f["outer_fold_held_out"] == held_out),
            None,
        )
        offset_ok = frozen_fold is not None and abs(float(frozen_fold["se_offset"]) - float(model.se_offset)) <= 1e-12
        params_ok = False
        if frozen_fold is not None:
            derived_params = {
                view: [threshold_v, bool(bright)]
                for view, (threshold_v, bright) in model.base.parameters.items()
            }
            params_ok = derived_params == frozen_fold.get("base_parameters")
        verification["fold_offsets_match_frozen"].append(bool(offset_ok))
        verification["base_parameters_match_frozen"].append(bool(params_ok))
        folds_meta.append(
            {
                "outer_fold_held_out": held_out,
                "training_specimens": sorted({r["specimen"] for r in outer_train}),
                "training_rois": len(outer_train),
                "test_rois": len(outer_test),
                "se_offset": float(model.se_offset),
                "se_offset_frozen": float(frozen_fold["se_offset"]) if frozen_fold else None,
                "base_parameters": {
                    view: [threshold_v, bool(bright)]
                    for view, (threshold_v, bright) in model.base.parameters.items()
                },
                "train_mean_fraction": train_mean,
                "label_calls_during_fit": len(fit_label_calls),
            }
        )

    verification["label_access_during_evidence"] = 0
    verification["expected_rows_compared"] = 6 * len(records)  # 6 decision policies; training_mean is a label-derived control not re-derived here
    verification["frozen_rows_total"] = len(frozen_rows_raw)
    verification["training_mean_rows_in_frozen"] = sum(1 for r in frozen_rows_raw if r["policy"] == "training_mean")
    verification["all_checks_passed"] = (
        len(verification["field_mismatches"]) == 0
        and verification["rows_compared"] == verification["expected_rows_compared"]
        and verification["frozen_rows_total"] == verification["expected_rows_compared"] + verification["training_mean_rows_in_frozen"]
        and verification["training_mean_rows_in_frozen"] == len(records)
        and all(verification["fold_offsets_match_frozen"])
        and all(verification["base_parameters_match_frozen"])
    )
    return {
        "supp_version": SUPP_VERSION,
        "records": records,
        "folds_meta": folds_meta,
        "verification": verification,
        "verified_against_frozen": bool(verification["all_checks_passed"]),
        "frozen_summary": frozen_summary,
        "threshold": threshold,
        "tolerance_pp": DEFAULT_TOLERANCE_PP,
        "outer_exposure_note": OUTER_EXPOSURE_NOTE,
        "data_dir": str(data_dir),
        "outer_dir": str(outer_dir),
    }


# ---------------------------------------------------------------------------
# Aggregation: specimen macro-average, both all-region and accepted metrics
# ---------------------------------------------------------------------------
def aggregate_policy_rows(rows, tolerance_pp=DEFAULT_TOLERANCE_PP):
    """Aggregate per-ROI policy rows (dicts with required keys).

    Mean inside each specimen, then equal-weight macro over specimens (matches
    ``reliable_sem.benchmark.summarize`` for accepted metrics), plus explicit
    all-region MAE / all-region IoU.  Cost is summed over ROIs.
    """
    specimens = sorted({r["specimen"] for r in rows})
    per_specimen = []
    for specimen in specimens:
        group = [r for r in rows if r["specimen"] == specimen]
        accepted = [r for r in group if r["accepted"]]
        n = len(group)
        n_acc = len(accepted)
        wrong_all = sum(1 for r in accepted if r["error_pp"] > tolerance_pp)
        per_specimen.append(
            {
                "specimen": specimen,
                "n_rois": n,
                "n_accepted": n_acc,
                "coverage": n_acc / n,
                "all_region_mae_pp": float(np.mean([r["error_pp"] for r in group])),
                "accepted_mae_pp": (
                    float(np.mean([r["error_pp"] for r in accepted])) if accepted else None
                ),
                "all_region_iou": (
                    float(np.mean([r["iou"] for r in group]))
                    if all(r.get("iou") is not None for r in group)
                    else None
                ),
                "accepted_iou": (
                    float(np.mean([r["iou"] for r in accepted]))
                    if accepted and all(r.get("iou") is not None for r in accepted)
                    else None
                ),
                "wrong_stop_fraction_of_all": wrong_all / n,
                "wrong_stop_fraction_of_accepted": (
                    wrong_all / n_acc if n_acc else None
                ),
                "total_cost_proxy": float(np.sum([r["cost_proxy"] for r in group])),
                "mean_cost_proxy": float(np.mean([r["cost_proxy"] for r in group])),
            }
        )

    def macro(key):
        vals = [s[key] for s in per_specimen if s[key] is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "n_rois": len(rows),
        "n_accepted": int(sum(1 for r in rows if r["accepted"])),
        "coverage": macro("coverage"),
        "all_region_mae_pp": macro("all_region_mae_pp"),
        "accepted_mae_pp": macro("accepted_mae_pp"),
        "all_region_iou": macro("all_region_iou"),
        "accepted_iou": macro("accepted_iou"),
        "wrong_stop_fraction_of_all": macro("wrong_stop_fraction_of_all"),
        "wrong_stop_fraction_of_accepted": macro("wrong_stop_fraction_of_accepted"),
        "total_cost_proxy": float(np.sum([r["cost_proxy"] for r in rows])),
        "mean_cost_proxy": float(np.mean([r["cost_proxy"] for r in rows])),
        "per_specimen": per_specimen,
    }


def policy_row_from_decision(policy_name, record, decision, tolerance_pp=DEFAULT_TOLERANCE_PP):
    """Evaluate a (supplementary) decision dict against a record's reference."""
    ev = record["evidence"]
    truth = record["truth"]
    reference = float(record["truth_fraction"])
    prediction = float(decision["prediction_fraction"])
    error_pp = 100.0 * abs(prediction - reference)
    mask_view = decision.get("mask_view", "low")
    if mask_view == "low":
        mask = ev.low_mask
    elif mask_view == "high":
        mask = ev.high_mask
    elif mask_view == "se":
        mask = ev.se_mask
    elif mask_view == "se_high":
        mask = record["view_masks"]["se_high"]
    else:
        raise ValueError(f"Unknown mask_view: {mask_view}")
    accepted = bool(decision["accepted"])
    return {
        "policy": policy_name,
        "specimen": record["specimen"],
        "roi": record["roi"],
        "held_out_specimen": record["held_out_specimen"],
        "prediction_fraction": prediction,
        "reference_fraction": reference,
        "signed_error_pp": 100.0 * (prediction - reference),
        "error_pp": error_pp,
        "iou": float(iou(mask, truth)),
        "accepted": accepted,
        "wrong_stop": bool(accepted and error_pp > tolerance_pp),
        "reason": decision.get("reason", ""),
        "requested": decision.get("requested", ""),
        "cost_proxy": float(decision["cost_proxy"]),
        "risk_at_stop_pp": float(decision.get("risk_at_stop_pp", float("nan"))),
        "reliability_score": float(decision.get("reliability_score", float("nan"))),
        "stop_stage": decision.get("stop_stage", ""),
    }


def build_policy_rows(records, policies, tolerance_pp=DEFAULT_TOLERANCE_PP):
    """Run policy callables over records.

    ``policies`` maps policy_name -> callable(record) -> decision dict.
    Returns (per_roi_rows, per_specimen_rows, macro_rows_by_policy).
    """
    per_roi = []
    per_spec = []
    macro = {}
    for name, fn in policies.items():
        rows = [policy_row_from_decision(name, rec, fn(rec), tolerance_pp) for rec in records]
        per_roi.extend(rows)
        agg = aggregate_policy_rows(rows, tolerance_pp)
        for s in agg["per_specimen"]:
            per_spec.append({"policy": name, **s})
        macro[name] = {k: v for k, v in agg.items() if k != "per_specimen"}
    return per_roi, per_spec, macro
