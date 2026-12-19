"""Export of the actual selected replay state: trace, numerical results, PNG assets, provenance.

Observation-mode exports contain only acquired observations, their Otsu masks, the
observation-state trace and the policy decision.  For a region that ABSTAINED no candidate
fraction is written.  Evaluation-only fields (reference fraction/mask, error, IoU against
reference, counterfactual candidates) are added only when ``include_evaluation`` is true,
the decision is final and the evaluation layer is enabled; they are placed under explicit
``evaluation_only`` keys / ``evaluation/`` asset paths.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import zipfile
from datetime import datetime, timezone
from typing import Any

from .engine_adapter import (
    COST_NOTE,
    COST_UNITS,
    MASK_SOURCE_TEXT,
    METHOD_NAME,
    NO_PHYSICAL_SCALE_NOTE,
    POLICY_NAME,
    POLICY_VIEWS,
    RESULT_VERSION,
    VIEW_META,
    WORKBENCH_VERSION,
    ObservationEngine,
    ReplaySession,
    config_dict,
)

TRACE_FIELDS = [
    "step",
    "action",
    "view",
    "view_label",
    "detector",
    "dwell_s",
    "dwell_us",
    "file_id",
    "width",
    "height",
    "step_cost_proxy",
    "cumulative_cost_proxy",
    "cost_units",
    "gate_stage",
    "threshold_T",
    "D_low",
    "D_high",
    "D_at_gate_or_stop",
    "iou_at_gate",
    "gate_passed",
    "gate_rule",
    "fractions_reported",
    "bse_low_fraction",
    "se_low_raw_fraction",
    "se_low_offset",
    "se_low_calibrated_fraction",
    "bse_high_fraction",
    "fused_fraction_reported",
    "decision_after_step",
    "decision_final_after_step",
    "decision_reason",
    "accepted",
    "state_after",
]


def _csv_text(fields: list[str], rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})
    return buf.getvalue()


def _blank_if_none(value: Any) -> Any:
    return "" if value is None else value


def build_trace_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for h in state["history"]:
        obs = h.get("observation") or {}
        ev = h.get("evidence") or {}
        dec = h.get("decision") or {}
        cost = h.get("cost") or {}
        fractions_reported = bool(ev.get("fractions_reported")) if h.get("evidence") is not None else False
        gate_stage = ev.get("stage")
        d_low = ev.get("D_low")
        d_high = ev.get("D_high")
        if gate_stage == "high+se":
            d_at = d_high
            iou_at = ev.get("iou_high_se")
        else:
            d_at = d_low
            iou_at = ev.get("iou_low_se")
        accepted = dec.get("accepted")
        rows.append(
            {
                "step": h["step"],
                "action": h.get("action"),
                "view": h.get("view"),
                "view_label": obs.get("view_label", VIEW_META.get(h.get("view", ""), {}).get("view_label", "")),
                "detector": obs.get("detector"),
                "dwell_s": obs.get("dwell_s"),
                "dwell_us": obs.get("dwell_us"),
                "file_id": obs.get("file_id"),
                "width": obs.get("width"),
                "height": obs.get("height"),
                "step_cost_proxy": cost.get("step_cost_proxy"),
                "cumulative_cost_proxy": cost.get("cumulative_cost_proxy"),
                "cost_units": COST_UNITS,
                "gate_stage": gate_stage,
                "threshold_T": ev.get("threshold"),
                "D_low": d_low,
                "D_high": d_high,
                "D_at_gate_or_stop": d_at,
                "iou_at_gate": iou_at,
                "gate_passed": ev.get("gate_passed"),
                "gate_rule": ev.get("gate_rule"),
                "fractions_reported": fractions_reported if h.get("evidence") is not None else None,
                "bse_low_fraction": ev.get("bse_low_fraction") if fractions_reported else None,
                "se_low_raw_fraction": ev.get("se_low_raw_fraction") if fractions_reported else None,
                "se_low_offset": ev.get("se_low_offset") if fractions_reported else None,
                "se_low_calibrated_fraction": ev.get("se_low_calibrated_fraction") if fractions_reported else None,
                "bse_high_fraction": ev.get("bse_high_fraction") if fractions_reported else None,
                "fused_fraction_reported": ev.get("fused_low_se", ev.get("fused_high_se")) if fractions_reported else None,
                "decision_after_step": dec.get("action"),
                "decision_final_after_step": dec.get("final"),
                "decision_reason": dec.get("reason"),
                "accepted": accepted,
                "state_after": h.get("state_after"),
            }
        )
    return rows


def build_roi_export(
    engine: ObservationEngine,
    evaluation_service: Any | None,
    session: ReplaySession,
    *,
    include_evaluation: bool = False,
    eval_enabled: bool | None = None,
) -> dict[str, Any]:
    """Return ``{"json": ..., "files": {relpath: bytes}, "trace_rows": [...], "summary_row": {...}}``."""
    if eval_enabled is None:
        eval_enabled = evaluation_service is not None
    with engine.lock:
        state = engine.public_state(session)
        roi = session.roi
        region = engine._region(roi)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        evaluation_payload: dict[str, Any] | None = None
        if include_evaluation:
            if not eval_enabled or evaluation_service is None:
                raise PermissionError("Evaluation layer is disabled; evaluation-only data cannot be exported.")
            if state["state"] != "decided":
                raise RuntimeError("Evaluation-only data can be exported only after the policy decision is final.")
            evaluation_payload = copy.deepcopy(evaluation_service.evaluate(roi))

        files: dict[str, bytes] = {}
        assets: list[dict[str, Any]] = []
        accepted = bool(state["state"] == "decided" and state["decision"] and state["decision"].get("accepted"))
        stopping_view = state["displayed_mask"]["view"] if state["displayed_mask"] else None
        fold = state["fold"]
        polarity = {v: fold["base_parameters"].get(v, {}).get("polarity") for v in POLICY_VIEWS}

        for obs in state["observations"]:
            view = obs["view"]
            if view not in POLICY_VIEWS:
                continue
            # 1) acquired observation (raw stored uint8 crop as grayscale PNG)
            p_img = f"observations/{roi}__{view}.png"
            files[p_img] = engine.image_png(roi, view)
            assets.append(
                {
                    "id": f"observation:{roi}:{view}",
                    "class": "acquired_observation",
                    "path": p_img,
                    "view": view,
                    "view_label": VIEW_META[view]["view_label"],
                    "detector": VIEW_META[view]["detector"],
                    "dwell_s": obs["dwell_s"],
                    "file_id": obs["file_id"],
                    "pixel_dimensions": [obs["height"], obs["width"]],
                    "units": "pixels (8-bit grayscale display of the stored crop)",
                    "scale": NO_PHYSICAL_SCALE_NOTE,
                    "provenance": {
                        "source_npy": obs["source_file"],
                        "data_dir": str(engine.paths.data_dir),
                        "display": "raw stored 8-bit crop, no rescaling; engine input is per-image 1st/99th percentile normalized",
                    },
                }
            )
            # 2) Otsu mask of the acquired view
            p_mask = f"masks/{roi}__{view}__otsu-mask.png"
            files[p_mask] = engine.mask_png(roi, view)
            if state["state"] != "decided":
                role = "acquired_view_inspection_mask (no accepted measurement yet)"
            elif accepted and view == stopping_view:
                role = "segmentation_mask_for_accepted_measurement (BSE mask of stopping stage; fused fraction is not mask area)"
            elif accepted:
                role = "cross_detector_inspection_mask (not the reported segmentation)"
            else:
                role = "inspection_mask_only (region ABSTAINED; no accepted segmentation or measurement)"
            assets.append(
                {
                    "id": f"mask:{roi}:{view}:otsu",
                    "class": "predicted_mask",
                    "path": p_mask,
                    "view": view,
                    "role": role,
                    "pixel_values": "0 = background, 255 = carbide mask",
                    "pixel_dimensions": [obs["height"], obs["width"]],
                    "units": "binary mask in pixel space (no physical area calibration)",
                    "provenance": {
                        "mask_source": MASK_SOURCE_TEXT[view],
                        "method": METHOD_NAME,
                        "polarity": polarity.get(view),
                        "fold": {"held_out": fold["held_out"], "training_specimens": fold["training_specimens"]},
                        "source_npy": obs["source_file"],
                    },
                }
            )
            # 3) composed overlay (acquired view + mask tint, alpha 0.55)
            p_ov = f"overlays/{roi}__{view}__overlay.png"
            files[p_ov] = engine.composed_overlay_png(roi, view)
            assets.append(
                {
                    "id": f"overlay:{roi}:{view}",
                    "class": "overlay_png",
                    "path": p_ov,
                    "view": view,
                    "role": role,
                    "tint_rgb": [192, 132, 252],
                    "blend_alpha": 0.55,
                    "pixel_dimensions": [obs["height"], obs["width"]],
                    "units": "RGB display image (pixel space; no physical scale bar)",
                    "provenance": {"base_observation": p_img, "mask": p_mask},
                }
            )

        trace_rows = build_trace_rows(state)
        trace_csv = _csv_text(TRACE_FIELDS, trace_rows)

        dec = state["decision"] or {}
        meas = state["measurement"]
        rel_by_key = {i["key"]: i for i in state["reliability"]["indicators"]}
        summary_row: dict[str, Any] = {
            "roi": roi,
            "specimen": region["specimen"],
            "held_out_fold": fold["held_out"],
            "training_specimens": ";".join(fold["training_specimens"]),
            "se_offset_fraction": fold["se_offset_fraction"],
            "se_offset_pp": fold["se_offset_pp"],
            "policy": POLICY_NAME,
            "method": METHOD_NAME,
            "result_version": RESULT_VERSION,
            "decision_threshold_T": state["threshold"],
            "tolerance_pp": state["tolerance_pp"],
            "state": state["state"],
            "decision_action": dec.get("action"),
            "decision_reason": dec.get("reason"),
            "accepted": dec.get("accepted"),
            "measurement_status": meas.get("status"),
            "reported_fraction": meas.get("fraction") if meas.get("status") == "accepted" else "",
            "reported_fraction_percent": meas.get("percent") if meas.get("status") == "accepted" else "",
            "withheld_note": meas.get("note") if meas.get("status") != "accepted" else "",
            "displayed_mask_view": state["displayed_mask"].get("view"),
            "displayed_mask_source": state["displayed_mask"].get("source") or "",
            "D_low": _blank_if_none(rel_by_key["mask_risk_low_se"]["value"]),
            "D_high": _blank_if_none(rel_by_key["mask_risk_high_se"]["value"]),
            "D_at_stop_or_gate": _blank_if_none(rel_by_key["d_at_stop"]["value"]),
            "reliability_score_engine": _blank_if_none(rel_by_key["reliability_score"]["value"]),
            "risk_at_stop_pp_engine": _blank_if_none(rel_by_key["risk_at_stop_pp"]["value"]),
            "acquired_views": ";".join(state["acquired"]),
            "steps": len(state["history"]),
            "cumulative_cost_proxy": state["cost"]["cumulative_cost_proxy"],
            "cost_units": COST_UNITS,
            "fused_estimator": meas.get("estimator", ""),
            "units": "fraction 0-1 (percent = 100 x fraction); error in percentage points; cost proxy units as defined",
            "scale_note": NO_PHYSICAL_SCALE_NOTE,
            "evaluation_included": bool(include_evaluation),
        }
        eval_summary_fields: list[str] = []
        if evaluation_payload is not None:
            act = evaluation_payload["actual"]
            s1 = evaluation_payload["stage1_candidate"]
            s2 = evaluation_payload["stage2_candidate"]
            summary_row.update(
                {
                    "evaluation_reference_fraction": evaluation_payload["reference"]["fraction"],
                    "evaluation_reference_percent": evaluation_payload["reference"]["percent"],
                    "evaluation_prediction_fraction": act["prediction_fraction"],
                    "evaluation_prediction_percent": act["prediction_percent"],
                    "evaluation_prediction_note": "accepted measurement" if act["accepted"] else "COUNTERFACTUAL withheld candidate (evaluation only; not accepted)",
                    "evaluation_error_pp": act["error_pp"],
                    "evaluation_signed_error_pp": act["signed_error_pp"],
                    "evaluation_wrong_stop": act["wrong_stop"],
                    "evaluation_iou_vs_reference": act["iou"],
                    "evaluation_outcome_class": act["outcome_class"],
                    "evaluation_stage1_candidate_fraction": s1["fraction"],
                    "evaluation_stage1_candidate_error_pp": s1["error_pp"],
                    "evaluation_stage1_wrong_stop_if_accepted": s1["wrong_stop_if_accepted"],
                    "evaluation_stage2_candidate_fraction": s2["fraction"],
                    "evaluation_stage2_candidate_error_pp": s2["error_pp"],
                    "evaluation_stage2_wrong_stop_if_accepted": s2["wrong_stop_if_accepted"],
                }
            )
            eval_summary_fields = [
                "evaluation_reference_fraction",
                "evaluation_reference_percent",
                "evaluation_prediction_fraction",
                "evaluation_prediction_percent",
                "evaluation_prediction_note",
                "evaluation_error_pp",
                "evaluation_signed_error_pp",
                "evaluation_wrong_stop",
                "evaluation_iou_vs_reference",
                "evaluation_outcome_class",
                "evaluation_stage1_candidate_fraction",
                "evaluation_stage1_candidate_error_pp",
                "evaluation_stage1_wrong_stop_if_accepted",
                "evaluation_stage2_candidate_fraction",
                "evaluation_stage2_candidate_error_pp",
                "evaluation_stage2_wrong_stop_if_accepted",
            ]
        summary_fields = [
            "roi", "specimen", "held_out_fold", "training_specimens", "se_offset_fraction", "se_offset_pp",
            "policy", "method", "result_version", "decision_threshold_T", "tolerance_pp", "state",
            "decision_action", "decision_reason", "accepted", "measurement_status", "reported_fraction",
            "reported_fraction_percent", "withheld_note", "displayed_mask_view", "displayed_mask_source",
            "D_low", "D_high", "D_at_stop_or_gate", "reliability_score_engine", "risk_at_stop_pp_engine",
            "acquired_views", "steps", "cumulative_cost_proxy", "cost_units", "fused_estimator", "units",
            "scale_note", "evaluation_included",
        ] + eval_summary_fields
        summary_csv = _csv_text(summary_fields, [summary_row])

        # evaluation-only assets
        if evaluation_payload is not None:
            p_ref = f"evaluation/{roi}__reference-mask.png"
            files[p_ref] = evaluation_service.reference_mask_png(roi)
            assets.append(
                {
                    "id": f"evaluation:reference_mask:{roi}",
                    "class": "evaluation_only_reference_mask",
                    "path": p_ref,
                    "pixel_values": "0 = background, 255 = reference carbide annotation",
                    "pixel_dimensions": [state["observations"][0]["height"], state["observations"][0]["width"]],
                    "units": "binary annotation mask in pixel space (approximate starter annotation)",
                    "provenance": {"source_npy": evaluation_payload["reference"]["label_source"], "note": evaluation_payload["reference"]["label_note"]},
                    "evaluation_only": True,
                }
            )
            p_ref_ov = f"evaluation/{roi}__reference-overlay.png"
            files[p_ref_ov] = evaluation_service.reference_overlay_png(roi, "bse_low")
            assets.append(
                {
                    "id": f"evaluation:reference_overlay:{roi}",
                    "class": "evaluation_only_reference_overlay",
                    "path": p_ref_ov,
                    "tint_rgb": [52, 211, 153],
                    "blend_alpha": 0.55,
                    "provenance": {"base_observation": "observations/" + f"{roi}__bse_low.png", "mask": p_ref},
                    "evaluation_only": True,
                }
            )
            files["evaluation/evaluation_only.json"] = (json.dumps(evaluation_payload, indent=2) + "\n").encode("utf-8")
            eval_rows = [
                {"group": "actual", "name": "METRIX_adaptive", "prediction_fraction": act["prediction_fraction"], "error_pp": act["error_pp"], "wrong_stop": act["wrong_stop"], "iou": act["iou"], "accepted": act["accepted"], "cost_proxy": act["cost_proxy"]}
            ]
            for name, cf in evaluation_payload["counterfactuals"].items():
                eval_rows.append(
                    {"group": "counterfactual_control", "name": name, "prediction_fraction": cf["prediction_fraction"], "error_pp": cf["error_pp"], "wrong_stop": cf["wrong_stop"], "iou": cf["iou"], "accepted": cf["accepted"], "cost_proxy": cf["cost_proxy"]}
                )
            for t in evaluation_payload["threshold_counterfactual"]["grid"]:
                eval_rows.append(
                    {"group": "threshold_counterfactual", "name": f"T={t['threshold']:.2f}", "prediction_fraction": t["prediction_fraction"], "error_pp": t["error_pp"], "wrong_stop": t["wrong_stop"], "iou": "", "accepted": t["accepted"], "cost_proxy": t["cost_proxy"]}
                )
            files["evaluation/evaluation_only.csv"] = _csv_text(
                ["group", "name", "prediction_fraction", "error_pp", "wrong_stop", "iou", "accepted", "cost_proxy"], eval_rows
            ).encode("utf-8")

        identifiers = {
            "roi": roi,
            "specimen": region["specimen"],
            "observation_ids": [a["id"] for a in assets if a["class"] == "acquired_observation"],
            "mask_ids": [a["id"] for a in assets if a["class"] == "predicted_mask"],
            "overlay_ids": [a["id"] for a in assets if a["class"] == "overlay_png"],
            "evaluation_asset_ids": [a["id"] for a in assets if a.get("evaluation_only")],
            "policy": POLICY_NAME,
            "result_version": RESULT_VERSION,
            "threshold": state["threshold"],
        }
        provenance = {
            "project": "METRIX — Reliability-Aware Microstructure Analysis (dFRYX LAB), Microscopy Hackathon 3, Challenge 3.19 Know When to Stop",
            "workbench_version": WORKBENCH_VERSION,
            "policy": POLICY_NAME,
            "method": METHOD_NAME,
            "result_version": RESULT_VERSION,
            "frozen_config": config_dict(engine.config),
            "engine": {
                "module": "src/reliable_sem/v1_final.py",
                "functions": ["fit_final_v1", "FinalV1Model.evidence", "decide_final", "evaluate_final_decision"],
                "fold_logic": "scripts/run_outer.py (specimen-held-out folds, guarded label loader)",
                "verification_vs_frozen_rows_csv": {
                    "source": engine.verification.get("source"),
                    "checked": engine.verification.get("checked"),
                    "matched": engine.verification.get("matched"),
                    "mismatches": len(engine.verification.get("mismatches", [])),
                },
            },
            "fold": fold,
            "data_dir": str(engine.paths.data_dir),
            "results_dir": str(engine.paths.results_dir),
            "read_only_sources": True,
            "evaluation_included": bool(include_evaluation),
            "units": {
                "fraction": "area fraction of eutectic carbide in the ROI (0-1)",
                "percent": "100 x fraction",
                "error_pp": "percentage points = 100 x |prediction_fraction - reference_fraction|",
                "D": "1 - IoU (cross-detector mask disagreement, 0-1; not an error estimate or probability)",
                "cost_proxy": COST_UNITS,
                "morphology": NO_PHYSICAL_SCALE_NOTE,
            },
            "cost": {"units": COST_UNITS, "note": COST_NOTE},
            "disclosures": [
                "Observation-state section contains no reference labels, errors or counterfactual outcomes.",
                "ABSTAINED regions have no accepted measurement; any prediction/error for them appears only under evaluation_only keys when include_evaluation=1.",
                "Fused accepted fraction is the two-detector mean, not the pixel area of the displayed BSE mask.",
                "1 - IoU is cross-detector mask disagreement, not an error estimate, confidence probability or uncertainty interval.",
                "se_high is not part of frozen METRIX v1; no se_high asset exists.",
                "No physical scale is available for processed crops; PNG assets are in pixel space with no scale bar.",
            ],
        }
        manifest: dict[str, Any] = {
            "export_format": "metrix-workbench-roi-export-v1",
            "exported_at": now,
            "identifiers": identifiers,
            "provenance": provenance,
            "observation_state": state,
            "assets": assets,
            "evaluation_included": bool(evaluation_payload is not None),
            "evaluation_only": evaluation_payload,
            "notes": [
                "manifest.json: this file. trace.csv: per-step observation-state trace. roi_summary.csv: single-row numerical summary.",
                "PNG files are listed in assets[] with ids, units and provenance; pixel dimensions 1024x1024, no physical scale bar.",
                "evaluation/ files and any keys containing 'evaluation_' are retrospective evaluation-only data.",
            ],
        }
        json_export = copy.deepcopy(manifest)
        json_export["csv"] = {"trace.csv": trace_csv, "roi_summary.csv": summary_csv}

        # ---------------- zip archive
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            zf.writestr("trace.csv", trace_csv)
            zf.writestr("roi_summary.csv", summary_csv)
            for rel, blob in files.items():
                zf.writestr(rel, blob)
        return {
            "json": json_export,
            "manifest": manifest,
            "files": files,
            "trace_rows": trace_rows,
            "summary_row": summary_row,
            "zip_bytes": buf.getvalue(),
            "filename_stem": f"METRIX_{roi}_{state['state']}" + ("_eval" if evaluation_payload is not None else ""),
            "state": state,
        }
