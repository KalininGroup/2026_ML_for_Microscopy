"""Read-only reader for the frozen METRIX v1_outer benchmark artefacts.

All numbers shown in the Benchmark tab come from ``results/v1_outer`` CSV/JSON files
(``METRIX_RESULTS_DIR``).  Anything derived here is computed transparently from
``rows.csv`` and cross-checked against ``policies_summary.csv`` / ``summary.json``.
Nothing is written and nothing here is used by the replay policy.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

MAIN_POLICIES = [
    "training_mean",
    "METRIX_fixed_low",
    "METRIX_fixed_high",
    "METRIX_se_calibrated",
    "METRIX_pair",
    "METRIX_high_pair",
    "METRIX_adaptive",
]
PRIMARY_POLICY = "METRIX_adaptive"

POLICY_ROLE = {
    "training_mean": "Starter control (training-specimen mean reference fraction; charged as one BSE-low view)",
    "METRIX_fixed_low": "Fixed acquisition control (BSE-low only, raw Otsu fraction, always accept)",
    "METRIX_fixed_high": "Fixed acquisition control (BSE-low + BSE-high, raw BSE-high fraction, always accept)",
    "METRIX_se_calibrated": "Calibrated single-detector control (SE-low + training-fold offset only; charged BSE-low + SE-low)",
    "METRIX_pair": "Fixed cheap pair (BSE-low + SE-low fused, always accept; no gate)",
    "METRIX_high_pair": "Fixed full pair (BSE-low + SE-low + BSE-high fused, always accept)",
    "METRIX_adaptive": "FROZEN PRIMARY: METRIX_adaptive (T = 0.70 mask-disagreement gate, abstain if high-stage gate fails)",
}
POLICY_SHORT = {
    "training_mean": "Training mean",
    "METRIX_fixed_low": "Fixed low BSE",
    "METRIX_fixed_high": "Fixed high BSE",
    "METRIX_se_calibrated": "SE calibrated",
    "METRIX_pair": "Pair (low+SE)",
    "METRIX_high_pair": "High pair",
    "METRIX_adaptive": "METRIX adaptive (T=0.70)",
}

EXPECTED_FILES = [
    "policies_summary.csv",
    "rows.csv",
    "random_rows.csv",
    "threshold_sensitivity_rows.csv",
    "budget_sweep.csv",
    "summary.json",
    "error_cost_coverage.png",
    "decision_trace.png",
    "segmentation_overlays.png",
    "risk_coverage.png",
    "per_specimen_performance.png",
    "decision_trace_examples.png",
]

ALL_REGION_NOTE = (
    "All-region candidate MAE (pp) = 100 x |prediction_fraction - reference_fraction| averaged over ALL 12 ROIs. "
    "For deterministic controls prediction_fraction is accepted everywhere. For METRIX_adaptive the 12th ROI "
    "(AsCast_Detail_Nital) was ABSTAINED: its stored candidate prediction (Stage-2 fused, withheld by the policy) "
    "is scored counterfactually. This is a characterisation of candidate error, NOT an accepted-measurement metric."
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() in ("null", "none", "nan"):
        return None
    return float(text)


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _normalise_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        out.append(
            {
                "policy": r["policy"],
                "specimen": r["specimen"],
                "roi": r["roi"],
                "prediction_fraction": _to_float(r["prediction_fraction"]),
                "reference_fraction": _to_float(r["reference_fraction"]),
                "error_pp": _to_float(r["error_pp"]),
                "iou": _to_float(r.get("iou")),
                "accepted": _to_bool(r["accepted"]),
                "reason": r["reason"],
                "requested": r["requested"].split(";") if r.get("requested") else [],
                "cost_proxy": _to_float(r["cost_proxy"]),
                "risk_at_stop_pp": _to_float(r.get("risk_at_stop_pp")),
                "reliability_score": _to_float(r.get("reliability_score")),
                "stop_stage": r.get("stop_stage", ""),
                "wrong_stop": _to_bool(r.get("wrong_stop", "False")),
                "outer_fold_held_out": r.get("outer_fold_held_out", r["specimen"]),
                "decision_threshold": _to_float(r.get("decision_threshold")),
                "mask_risk_low_se": _to_float(r.get("mask_risk_low_se")),
                "mask_risk_high_se": _to_float(r.get("mask_risk_high_se")),
                "fused_low_se": _to_float(r.get("fused_low_se")),
                "fused_high_se": _to_float(r.get("fused_high_se")),
                "low_pred": _to_float(r.get("low_pred")),
                "se_pred": _to_float(r.get("se_pred")),
                "high_pred": _to_float(r.get("high_pred")),
            }
        )
    return out


def compute_metrics_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute accepted-only, pooled, all-region and per-specimen metrics from row dicts."""
    by_spec: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_spec.setdefault(r["specimen"], []).append(r)
    per_spec = []
    for specimen, group in by_spec.items():
        accepted = [r for r in group if r["accepted"]]
        wrong_acc = [r for r in accepted if r["wrong_stop"]]
        ious = [r["iou"] for r in accepted if r["iou"] is not None]
        per_spec.append(
            {
                "specimen": specimen,
                "n_rois": len(group),
                "n_accepted": len(accepted),
                "coverage": len(accepted) / len(group),
                "accepted_mae_pp": _mean([r["error_pp"] for r in accepted]),
                "all_region_mae_pp": _mean([r["error_pp"] for r in group]),
                "accepted_iou": _mean(ious) if accepted and len(ious) == len(accepted) else None,
                "wrong_stop_count_accepted": len(wrong_acc),
                "wrong_stop_fraction_of_all": len(wrong_acc) / len(group),
                "wrong_stop_fraction_of_accepted": (len(wrong_acc) / len(accepted)) if accepted else None,
                "mean_cost_proxy_per_roi": _mean([r["cost_proxy"] for r in group]),
                "total_cost_proxy": sum(r["cost_proxy"] for r in group),
            }
        )

    def macro(key: str) -> float | None:
        vals = [e[key] for e in per_spec if e[key] is not None]
        return _mean(vals)

    accepted_all = [r for r in rows if r["accepted"]]
    return {
        "n_rois": len(rows),
        "n_accepted": len(accepted_all),
        "n_abstained": len(rows) - len(accepted_all),
        "coverage": macro("coverage"),
        "accepted_mae_macro_pp": macro("accepted_mae_pp"),
        "accepted_mae_pooled_pp": _mean([r["error_pp"] for r in accepted_all]),
        "all_region_mae_macro_pp": macro("all_region_mae_pp"),
        "all_region_mae_pooled_pp": _mean([r["error_pp"] for r in rows]),
        "accepted_iou_macro": macro("accepted_iou"),
        "wrong_stop_fraction_of_all": macro("wrong_stop_fraction_of_all"),
        "wrong_stop_fraction_of_accepted": macro("wrong_stop_fraction_of_accepted"),
        "total_cost_proxy_all_rois": sum(r["cost_proxy"] for r in rows),
        "mean_cost_proxy_per_roi": _mean([r["cost_proxy"] for r in rows]),
        "escalated_rois": sum(1 for r in rows if "bse_high" in r["requested"]),
        "per_specimen": per_spec,
    }


def _close(a: float | None, b: float | None, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def load_benchmark(results_dir: Path | str) -> dict[str, Any]:
    results_dir = Path(results_dir)
    v1 = results_dir / "v1_outer"
    payload: dict[str, Any] = {
        "available": False,
        "result_version": "v1_outer (frozen)",
        "results_dir": str(v1),
        "source": "results/v1_outer (read-only frozen artefacts, not modified by the workbench)",
    }
    files = []
    for name in EXPECTED_FILES:
        path = v1 / name
        if path.exists():
            files.append(
                {
                    "name": name,
                    "available": True,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "kind": "figure_png" if name.endswith(".png") else ("json" if name.endswith(".json") else "csv"),
                    "url": f"/api/benchmark/source/{name}",
                }
            )
        else:
            files.append({"name": name, "available": False, "url": None, "kind": "missing"})
    payload["files"] = files

    required = ["policies_summary.csv", "rows.csv", "budget_sweep.csv", "summary.json"]
    missing = [n for n in required if not (v1 / n).exists()]
    if missing:
        payload["error"] = f"Frozen v1_outer result files missing in {v1}: {', '.join(missing)}"
        return payload

    try:
        summary = json.loads((v1 / "summary.json").read_text(encoding="utf-8"))
        policies_summary = _read_csv(v1 / "policies_summary.csv")
        main_rows = _normalise_rows(_read_csv(v1 / "rows.csv"))
        random_rows = _normalise_rows(_read_csv(v1 / "random_rows.csv")) if (v1 / "random_rows.csv").exists() else []
        sensitivity_rows = _normalise_rows(_read_csv(v1 / "threshold_sensitivity_rows.csv")) if (v1 / "threshold_sensitivity_rows.csv").exists() else []
        budget_rows = _read_csv(v1 / "budget_sweep.csv")
    except Exception as exc:
        payload["error"] = f"Could not parse frozen v1_outer artefacts: {type(exc).__name__}: {exc}"
        return payload

    payload["available"] = True
    payload["config"] = summary.get("config")
    payload["tolerance_pp"] = float(summary.get("tolerance_pp", 5.0))
    payload["threshold_grid"] = summary.get("threshold_grid")
    payload["random_seeds"] = summary.get("random_seeds")
    payload["cost_units"] = summary.get("cost_units")
    payload["cost_formula"] = "view_cost = dwell_s * 1e6 * pixel_count (1024x1024 = 1,048,576 px); summed over distinct requested views; cumulative per ROI"
    payload["cost_note"] = "Proxy only — not measured acquisition time and not electron dose."
    payload["outer_test_exposure_disclosure"] = summary.get("outer_test_exposure_disclosure")
    payload["cautions"] = summary.get("cautions", [])
    payload["folds"] = [
        {
            "held_out_specimen": f["outer_fold_held_out"],
            "training_specimens": f["training_specimens"],
            "training_rois": f["training_rois"],
            "test_rois": f["test_rois"],
            "se_offset_fraction": f["se_offset"],
            "se_offset_pp": 100.0 * f["se_offset"],
            "base_parameters": {
                v: {"threshold": p[0], "polarity": "bright" if p[1] else "dark"} for v, p in f["base_parameters"].items()
            },
        }
        for f in summary.get("folds", [])
    ]

    # ---------------- main rows by policy
    rows_by_policy: dict[str, list[dict[str, Any]]] = {}
    for r in main_rows:
        rows_by_policy.setdefault(r["policy"], []).append(r)
    computed_main = {p: compute_metrics_from_rows(rs) for p, rs in rows_by_policy.items()}

    # ---------------- policies_summary.csv rows (all 37)
    ps_by_policy = {r["policy"]: r for r in policies_summary}
    policies: list[dict[str, Any]] = []
    mismatch: list[dict[str, Any]] = []
    always_high_total = computed_main.get("METRIX_fixed_high", {}).get("total_cost_proxy_all_rois")
    for r in policies_summary:
        name = r["policy"]
        computed = computed_main.get(name)
        entry: dict[str, Any] = {
            "policy": name,
            "short_label": POLICY_SHORT.get(name, name),
            "role": POLICY_ROLE.get(name, "Threshold sensitivity sweep point (post-hoc, all thresholds reported)" if name.startswith("METRIX_adaptive_T") else "Equal-cost random comparator seed (accept all; escalation subset drawn at random)"),
            "category": "main" if name in MAIN_POLICIES else ("threshold" if name.startswith("METRIX_adaptive_T") else "random_seed"),
            "is_primary": name == PRIMARY_POLICY,
            "n_rois": int(float(r["n_rois"])),
            "n_accepted": int(float(r["n_accepted"])),
            "coverage": _to_float(r["coverage"]),
            "accepted_mae_macro_pp": _to_float(r["mae_pp"]),
            "accepted_iou_macro": _to_float(r["iou"]),
            "wrong_stop_fraction_of_all": _to_float(r["wrong_stop_fraction_of_all"]),
            "wrong_stop_fraction_of_accepted": _to_float(r["wrong_stop_fraction_of_accepted"]),
            "mean_cost_proxy_per_roi": _to_float(r["cost_proxy"]),
            "total_cost_proxy_all_rois": _to_float(r["total_cost_proxy_all_rois"]),
            "percent_of_always_high_cost": (100.0 * float(r["total_cost_proxy_all_rois"]) / always_high_total) if always_high_total else None,
            "source": "policies_summary.csv",
        }
        if computed is not None:
            entry.update(
                {
                    "accepted_mae_pooled_pp": computed["accepted_mae_pooled_pp"],
                    "all_region_mae_macro_pp": computed["all_region_mae_macro_pp"],
                    "all_region_mae_pooled_pp": computed["all_region_mae_pooled_pp"],
                    "escalated_rois": computed["escalated_rois"],
                    "n_abstained": computed["n_abstained"],
                    "per_specimen": computed["per_specimen"],
                    "derived_from": "rows.csv (all-region and pooled fields computed by workbench.benchmark; accepted macro fields cross-checked against policies_summary.csv)",
                }
            )
            # cross-check every overlapping field against policies_summary.csv
            checks = [
                ("coverage", entry["coverage"], computed["coverage"]),
                ("accepted_mae_macro_pp", entry["accepted_mae_macro_pp"], computed["accepted_mae_macro_pp"]),
                ("accepted_iou_macro", entry["accepted_iou_macro"], computed["accepted_iou_macro"]),
                ("wrong_stop_fraction_of_all", entry["wrong_stop_fraction_of_all"], computed["wrong_stop_fraction_of_all"]),
                ("wrong_stop_fraction_of_accepted", entry["wrong_stop_fraction_of_accepted"], computed["wrong_stop_fraction_of_accepted"]),
                ("total_cost_proxy_all_rois", entry["total_cost_proxy_all_rois"], computed["total_cost_proxy_all_rois"]),
                ("mean_cost_proxy_per_roi", entry["mean_cost_proxy_per_roi"], computed["mean_cost_proxy_per_roi"]),
            ]
            for field, frozen, calc in checks:
                if not _close(frozen, calc):
                    mismatch.append({"policy": name, "field": field, "policies_summary": frozen, "computed_from_rows": calc})
            if entry["n_accepted"] != computed["n_accepted"]:
                mismatch.append({"policy": name, "field": "n_accepted", "policies_summary": entry["n_accepted"], "computed_from_rows": computed["n_accepted"]})
        policies.append(entry)

    payload["policies"] = policies
    payload["main_policies"] = [p for p in policies if p["category"] == "main"]
    payload["primary"] = next((p for p in policies if p["is_primary"]), None)

    # ---------------- cross-check summary.json "policies" block
    summary_mismatch = []
    for name, entry in computed_main.items():
        s = (summary.get("policies") or {}).get(name)
        if not s:
            summary_mismatch.append({"policy": name, "field": "<presence>", "issue": "missing in summary.json"})
            continue
        for key, calc_key in [
            ("coverage", "coverage"),
            ("mae_pp", "accepted_mae_macro_pp"),
            ("iou", "accepted_iou_macro"),
            ("wrong_stop_fraction_of_all", "wrong_stop_fraction_of_all"),
            ("wrong_stop_fraction_of_accepted", "wrong_stop_fraction_of_accepted"),
        ]:
            if not _close(s.get(key), computed_main[name][calc_key]):
                summary_mismatch.append({"policy": name, "field": key, "summary_json": s.get(key), "computed_from_rows": computed_main[name][calc_key]})
        if not _close(s.get("total_cost_proxy_all_rois"), computed_main[name]["total_cost_proxy_all_rois"]):
            summary_mismatch.append({"policy": name, "field": "total_cost_proxy_all_rois", "summary_json": s.get("total_cost_proxy_all_rois"), "computed_from_rows": computed_main[name]["total_cost_proxy_all_rois"]})
        for ps, cs in zip(s.get("per_specimen", []), computed_main[name]["per_specimen"]):
            for key, calc_key in [("coverage", "coverage"), ("mae_pp", "accepted_mae_pp"), ("iou", "accepted_iou"), ("wrong_stop_fraction_of_all", "wrong_stop_fraction_of_all"), ("wrong_stop_fraction_of_accepted", "wrong_stop_fraction_of_accepted"), ("cost_proxy", "mean_cost_proxy_per_roi")]:
                if not _close(ps.get(key), cs[calc_key]):
                    summary_mismatch.append({"policy": name, "specimen": cs["specimen"], "field": key, "summary_json": ps.get(key), "computed_from_rows": cs[calc_key]})
    payload["crosscheck"] = {
        "policies_summary_vs_rows_consistent": len(mismatch) == 0,
        "policies_summary_mismatches": mismatch,
        "summary_json_vs_rows_consistent": len(summary_mismatch) == 0,
        "summary_json_mismatches": summary_mismatch,
        "note": "Workbench recomputes accepted-only macro MAE, pooled MAE, all-region candidate MAE, per-specimen metrics and cost totals from rows.csv and compares overlapping fields to policies_summary.csv and summary.json.",
    }

    # ---------------- equal-cost random comparator (seeds 0-19)
    seed_block = summary.get("random_equal_cost_seed_summary", {})
    random_policy_names = sorted({r["policy"] for r in random_rows})
    random_equal_cost: dict[str, Any] = {
        "label": "Equal-cost random escalation (20 seeds, same per-fold escalation count as METRIX_adaptive)",
        "n_seeds": len(random_policy_names),
        "seeds": summary.get("random_seeds"),
        "policy_names": random_policy_names,
        "coverage": seed_block.get("coverage"),
        "accepted_mae_macro_pp": seed_block.get("mae_pp"),
        "all_region_mae_macro_pp": seed_block.get("mae_pp"),  # coverage is 1.0 every seed -> all-region == accepted
        "accepted_iou_macro": seed_block.get("iou"),
        "wrong_stop_fraction_of_all": seed_block.get("wrong_stop_fraction_of_all"),
        "wrong_stop_fraction_of_accepted": seed_block.get("wrong_stop_fraction_of_accepted"),
        "mean_cost_proxy_per_roi": seed_block.get("cost_proxy"),
        "total_cost_proxy_all_rois": seed_block.get("total_cost_proxy_all_rois"),
        "percent_of_always_high_cost": (100.0 * seed_block["total_cost_proxy_all_rois"]["mean"] / always_high_total) if always_high_total and seed_block.get("total_cost_proxy_all_rois") else None,
        "equal_cost_to_adaptive": True,
        "matched_coverage_with_adaptive": False,
        "note": (
            "Random escalation draws, in each outer fold, the same number of escalated ROIs as METRIX_adaptive (one in total) "
            "but always accepts, so coverage is 1.00 versus 0.9167 for METRIX_adaptive. It is matched on total cost proxy only, "
            "NOT on coverage. Its predictions are Stage-1 fusion for non-escalated and Stage-2 fusion for escalated ROIs."
        ),
    }
    payload["random_equal_cost"] = random_equal_cost

    # ---------------- threshold sensitivity (budget_sweep adaptive_threshold)
    threshold_points = []
    for r in budget_rows:
        if r.get("kind") != "adaptive_threshold":
            continue
        threshold_points.append(
            {
                "threshold": float(r["setting"]),
                "primary": abs(float(r["setting"]) - float(summary.get("config", {}).get("mask_threshold", 0.70))) < 1e-12,
                "n": int(float(r["n"])),
                "coverage": float(r["coverage"]),
                "accepted_mae_macro_pp": _to_float(r["macro_mae_pp"]),
                "accepted_mae_pooled_pp": _to_float(r["mae_pp"]),
                "accepted_iou_macro": _to_float(r["macro_iou"]),
                "wrong_stop_fraction_of_all": _to_float(r["wrong_stop_all"]),
                "wrong_stop_fraction_of_accepted": _to_float(r["macro_wrong_stop_accepted"]),
                "total_cost_proxy_all_rois": _to_float(r["total_cost_proxy_all_rois"]),
                "escalated_rois": int(float(r["escalated_rois"])),
                "source": "budget_sweep.csv (kind=adaptive_threshold)",
            }
        )
    threshold_points.sort(key=lambda x: x["threshold"])
    payload["threshold_sensitivity"] = threshold_points
    # cross-check threshold sweep values against policies_summary and threshold_sensitivity_rows
    ts_mismatch = []
    for pt in threshold_points:
        name = f"METRIX_adaptive_T{pt['threshold']:.2f}"
        ps = ps_by_policy.get(name)
        if ps:
            for field, key in [("accepted_mae_macro_pp", "mae_pp"), ("accepted_iou_macro", "iou"), ("wrong_stop_fraction_of_all", "wrong_stop_fraction_of_all"), ("wrong_stop_fraction_of_accepted", "wrong_stop_fraction_of_accepted"), ("total_cost_proxy_all_rois", "total_cost_proxy_all_rois"), ("coverage", "coverage")]:
                if not _close(pt[field], _to_float(ps[key])):
                    ts_mismatch.append({"policy": name, "field": field, "policies_summary": _to_float(ps[key]), "budget_sweep": pt[field]})
        srows = [r for r in sensitivity_rows if r["policy"] == name]
        if srows:
            calc = compute_metrics_from_rows(srows)
            for field, calc_key in [("coverage", "coverage"), ("accepted_mae_macro_pp", "accepted_mae_macro_pp"), ("accepted_iou_macro", "accepted_iou_macro"), ("wrong_stop_fraction_of_all", "wrong_stop_fraction_of_all"), ("wrong_stop_fraction_of_accepted", "wrong_stop_fraction_of_accepted"), ("total_cost_proxy_all_rois", "total_cost_proxy_all_rois")]:
                if not _close(pt[field], calc[calc_key]):
                    ts_mismatch.append({"policy": name, "field": field, "from_rows": calc[calc_key], "budget_sweep": pt[field]})
    payload["threshold_crosscheck"] = {"consistent": len(ts_mismatch) == 0, "mismatches": ts_mismatch}

    # ---------------- random budget sweep k = 0..4 (20 seeds each)
    rb_by_k: dict[int, list[dict[str, Any]]] = {}
    for r in budget_rows:
        if r.get("kind") == "random_budget":
            rb_by_k.setdefault(int(r["setting"]), []).append(r)
    random_budget = []
    for k in sorted(rb_by_k):
        group = rb_by_k[k]
        random_budget.append(
            {
                "k_per_fold": k,
                "n_seeds": len(group),
                "escalated_rois_mean": _mean([float(r["escalated_rois"]) for r in group]),
                "coverage_mean": _mean([float(r["coverage"]) for r in group]),
                "accepted_mae_macro_mean_pp": _mean([float(r["macro_mae_pp"]) for r in group]),
                "accepted_mae_pooled_mean_pp": _mean([float(r["mae_pp"]) for r in group]),
                "accepted_iou_macro_mean": _mean([float(r["macro_iou"]) for r in group]),
                "wrong_stop_fraction_of_all_mean": _mean([float(r["wrong_stop_all"]) for r in group]),
                "total_cost_proxy_mean": _mean([float(r["total_cost_proxy_all_rois"]) for r in group]),
                "note": "Random escalation of k ROIs per specimen-held-out fold (4 ROIs per fold); always accept (coverage 1.00).",
            }
        )
    payload["random_budget_sweep"] = random_budget

    # ---------------- per-ROI rows for the primary policy (retrospective evaluation table)
    primary_rows = []
    for r in sorted(rows_by_policy.get(PRIMARY_POLICY, []), key=lambda x: (x["specimen"], x["roi"])):
        if r["accepted"] and not r["wrong_stop"]:
            outcome = "accurate_accept"
        elif r["accepted"] and r["wrong_stop"]:
            outcome = "wrong_accept"
        elif r["error_pp"] > float(payload["tolerance_pp"]):
            outcome = "abstained (withheld candidate would have been wrong)"
        else:
            outcome = "abstained (withheld candidate within tolerance)"
        primary_rows.append(
            {
                "roi": r["roi"],
                "specimen": r["specimen"],
                "accepted": r["accepted"],
                "reason": r["reason"],
                "requested": r["requested"],
                "stop_stage": r["stop_stage"],
                "prediction_fraction": r["prediction_fraction"],
                "prediction_note": "accepted measurement" if r["accepted"] else "COUNTERFACTUAL withheld Stage-2 candidate (evaluation only; not an accepted measurement)",
                "reference_fraction": r["reference_fraction"],
                "reference_note": "evaluation-only reference annotation",
                "error_pp": r["error_pp"],
                "signed_error_pp": 100.0 * (r["prediction_fraction"] - r["reference_fraction"]),
                "wrong_stop": r["wrong_stop"],
                "iou": r["iou"],
                "cost_proxy": r["cost_proxy"],
                "risk_at_stop_pp": r["risk_at_stop_pp"],
                "reliability_score": r["reliability_score"],
                "mask_risk_low_se": r["mask_risk_low_se"],
                "mask_risk_high_se": r["mask_risk_high_se"],
                "decision_threshold": r["decision_threshold"],
                "outcome": outcome,
            }
        )
    payload["primary_roi_rows"] = primary_rows

    # ---------------- checks / validation markers
    primary = payload["primary"] or {}
    payload["key_checks"] = {
        "primary_policy": PRIMARY_POLICY,
        "coverage": primary.get("coverage"),
        "n_accepted": primary.get("n_accepted"),
        "accepted_mae_macro_pp": primary.get("accepted_mae_macro_pp"),
        "accepted_mae_pooled_pp": primary.get("accepted_mae_pooled_pp"),
        "all_region_mae_macro_pp": primary.get("all_region_mae_macro_pp"),
        "all_region_mae_pooled_pp": primary.get("all_region_mae_pooled_pp"),
        "wrong_stop_fraction_of_all": primary.get("wrong_stop_fraction_of_all"),
        "wrong_stop_fraction_of_accepted": primary.get("wrong_stop_fraction_of_accepted"),
        "accepted_iou_macro": primary.get("accepted_iou_macro"),
        "total_cost_proxy_all_rois": primary.get("total_cost_proxy_all_rois"),
        "accepted_roi_count_expected": 11,
        "all_region_mae_note": ALL_REGION_NOTE,
    }

    payload["disclosures"] = [
        "OUTER-TEST EXPOSURE: " + str(summary.get("outer_test_exposure_disclosure", "")),
        "UNEQUAL COVERAGE: METRIX_adaptive accepts 11/12 ROIs (0.9167); every deterministic control and the equal-cost random comparator accept 12/12 (1.00). Accepted-only MAE is computed on accepted regions only and is not directly comparable at face value across different coverages; all-region candidate MAE and per-specimen results are shown alongside.",
        "EQUAL-COST RANDOM IS NOT MATCHED ON COVERAGE: it matches the total cost proxy of METRIX_adaptive (20,552,089.6) but accepts all 12 ROIs (coverage 1.00 vs 0.9167).",
        "RETROSPECTIVE: frozen v1_outer results were produced once after the freeze; the outer test was previously exposed. Treat all numbers as retrospective validation, not pristine held-out confirmation.",
        "TINY BENCHMARK: 3 specimens, 12 ROIs (4 per held-out specimen fold). One ROI moves coverage by 8.3 pp. No confidence intervals or significance claims.",
        "COST IS A PROXY: dwell_s * 1e6 * pixel_count summed over distinct requested views; not measured acquisition time or electron dose.",
        "MASKS ARE APPROXIMATE: starter reference annotations are approximate; IoU is measured against them (EutecticCarbides_all class).",
    ]
    return payload


def benchmark_public(results_dir: Path | str) -> dict[str, Any]:
    data = load_benchmark(results_dir)
    data["all_region_mae_note"] = ALL_REGION_NOTE
    # W3: explicit retrospective flags — this endpoint holds frozen evaluation data only and is never
    # read by replay/observation-state endpoints.
    data["retrospective"] = True
    data["evaluation_only"] = True
    data["contains_reference_annotations"] = True
    data["replay_isolation_note"] = (
        "Retrospective frozen-results evaluation data (per-ROI reference fractions, errors, wrong-stop flags and the withheld "
        "counterfactual candidate for the abstained ROI). Served only on /api/benchmark for the Benchmark tab; it is never called by, "
        "merged into, or required for replay/observation-state endpoints, which never read or return reference/error fields "
        "(see tests test_benchmark_isolated_from_undecided_replay_session and test_hiding_evaluation_data_does_not_change_any_decision)."
    )
    return data
