"""Evaluation-only retrospective layer for the METRIX Workbench.

This module is deliberately separate from :mod:`workbench.engine_adapter` (observation
state).  It is the ONLY workbench code path that reads a held-out ROI's reference label
(``labels/<roi>.npy``) or computes reference fractions, errors, IoU against reference,
wrong-stop flags and counterfactual outcomes.  Its outputs are shown only when the user
explicitly enables Evaluation mode AFTER the replay decision is final, and they are never
accepted, stored or read by the observation-state engine or the decision functions.
"""

from __future__ import annotations

import importlib.util
import io
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .engine_adapter import POLICY_NAME, REPO_ROOT, RESULT_VERSION, ObservationEngine, UnknownROI

from reliable_sem.v1_final import (  # noqa: E402  (sys.path prepared by engine_adapter)
    decide_final,
    evaluate_final_decision,
    fixed_high_decision,
    fixed_low_decision,
    pair_fusion_decision,
)

THRESHOLD_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))  # 0.50..0.95 (frozen grid)


def _load_frozen_controls():
    """Load the frozen control-decision functions from scripts/run_outer.py (read-only)."""
    path = REPO_ROOT / "scripts" / "run_outer.py"
    spec = importlib.util.spec_from_file_location("metrix_frozen_run_outer", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise RuntimeError(f"Cannot import frozen controls from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.high_pair_decision, module.se_calibrated_decision


class EvaluationService:
    """Retrospective evaluation only — never called by replay/observation endpoints."""

    def __init__(self, engine: ObservationEngine) -> None:
        self.engine = engine
        self.lock = threading.RLock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._png_cache: dict[tuple[str, str], bytes] = {}
        self.high_pair_decision, self.se_calibrated_decision = _load_frozen_controls()

    # ------------------------------------------------------------------ labels (evaluation only)

    def reference_mask(self, roi: str) -> np.ndarray:
        self.engine._region(roi)  # raises UnknownROI
        return np.asarray(self.engine.dataset.label(roi), dtype=bool)

    # ------------------------------------------------------------------ evaluation payload

    def evaluate(self, roi: str) -> dict[str, Any]:
        with self.lock, self.engine.lock:
            self.engine.ensure_ready()
            if roi in self._cache:
                return self._cache[roi]
            try:
                region = self.engine._region(roi)
            except KeyError as exc:
                raise UnknownROI(roi) from exc
            model = self.engine._fold_model_for_roi(roi)
            tolerance = float(self.engine.tolerance_pp)
            # ---- retrospective evidence: all frozen policy views + engine decision (label-free)
            evidence = model.evidence(region, self.engine.store)
            decision = decide_final(evidence, model.config)
            # ---- reference label read ONLY here, AFTER the decision exists
            truth = self.reference_mask(roi)
            reference = float(truth.mean())
            row = evaluate_final_decision(POLICY_NAME, evidence, decision, truth, tolerance)
            prediction = float(row["prediction_fraction"])
            accepted = bool(row["accepted"])
            wrong_stop = bool(row["wrong_stop"])
            signed_error_pp = 100.0 * (prediction - reference)
            if accepted and not wrong_stop:
                outcome_class = "accurate_accept"
                outcome_text = "Accepted measurement within the 5 pp tolerance (retrospective)."
            elif accepted and wrong_stop:
                outcome_class = "wrong_accept"
                outcome_text = "Wrong acceptance: the policy accepted, but |error| exceeds the 5 pp tolerance (retrospective)."
            elif (not accepted) and row["error_pp"] > tolerance:
                outcome_class = "abstention_avoided_wrong_accept"
                outcome_text = (
                    "Abstained: the policy reported no accepted measurement. The withheld candidate would have exceeded the "
                    "5 pp tolerance if it had been accepted (counterfactual, evaluation only)."
                )
            else:
                outcome_class = "abstention_on_tolerance_ok_candidate"
                outcome_text = (
                    "Abstained: the policy reported no accepted measurement, although the withheld candidate would have been "
                    "within the 5 pp tolerance (counterfactual, evaluation only)."
                )

            def cf_entry(name: str, dec: dict[str, Any], note: str) -> dict[str, Any]:
                r = evaluate_final_decision(name, evidence, dec, truth, tolerance)
                return {
                    "policy": name,
                    "counterfactual": True,
                    "note": note,
                    "prediction_fraction": float(r["prediction_fraction"]),
                    "prediction_percent": 100.0 * float(r["prediction_fraction"]),
                    "reference_fraction": float(r["reference_fraction"]),
                    "error_pp": float(r["error_pp"]),
                    "signed_error_pp": 100.0 * (float(r["prediction_fraction"]) - float(r["reference_fraction"])),
                    "iou": float(r["iou"]),
                    "accepted": bool(r["accepted"]),
                    "reason": r["reason"],
                    "requested": r["requested"].split(";"),
                    "cost_proxy": float(r["cost_proxy"]),
                    "wrong_stop": bool(r["wrong_stop"]),
                    "stop_stage": r["stop_stage"],
                    "tolerance_pp": tolerance,
                }

            pair = pair_fusion_decision(evidence)
            high_pair = self.high_pair_decision(evidence)
            se_cal = self.se_calibrated_decision(evidence)
            low_only = fixed_low_decision(evidence)
            high_only = fixed_high_decision(evidence)
            counterfactuals = {
                "METRIX_pair": cf_entry(
                    "METRIX_pair",
                    pair,
                    "Counterfactual control: accept the Stage-1 fused candidate (BSE-low + calibrated SE-low) without the gate.",
                ),
                "METRIX_high_pair": cf_entry(
                    "METRIX_high_pair",
                    high_pair,
                    "Counterfactual control: always acquire BSE-low + SE-low + BSE-high and accept the Stage-2 fused candidate.",
                ),
                "METRIX_se_calibrated": cf_entry(
                    "METRIX_se_calibrated",
                    se_cal,
                    "Counterfactual control: calibrated SE-low fraction only (mask = SE-low mask).",
                ),
                "METRIX_fixed_low": cf_entry(
                    "METRIX_fixed_low",
                    low_only,
                    "Counterfactual control: accept raw BSE-low fraction only.",
                ),
                "METRIX_fixed_high": cf_entry(
                    "METRIX_fixed_high",
                    high_only,
                    "Counterfactual control: always acquire BSE-low + BSE-high and accept raw BSE-high fraction.",
                ),
            }

            threshold_rows = []
            for t in THRESHOLD_GRID:
                cfg = replace(model.config, mask_threshold=t)
                dec_t = decide_final(evidence, cfg)
                r_t = evaluate_final_decision(f"METRIX_adaptive_T{t:.2f}", evidence, dec_t, truth, tolerance)
                threshold_rows.append(
                    {
                        "threshold": float(t),
                        "primary": bool(abs(t - float(model.config.mask_threshold)) < 1e-12),
                        "action": "ACCEPT" if r_t["accepted"] else "ABSTAIN",
                        "accepted": bool(r_t["accepted"]),
                        "reason": r_t["reason"],
                        "requested": r_t["requested"].split(";"),
                        "stop_stage": r_t["stop_stage"],
                        "prediction_fraction": float(r_t["prediction_fraction"]),
                        "prediction_percent": 100.0 * float(r_t["prediction_fraction"]),
                        "error_pp": float(r_t["error_pp"]),
                        "signed_error_pp": 100.0 * (float(r_t["prediction_fraction"]) - reference),
                        "wrong_stop": bool(r_t["wrong_stop"]),
                        "cost_proxy": float(r_t["cost_proxy"]),
                    }
                )

            payload: dict[str, Any] = {
                "evaluation_only": True,
                "retrospective": True,
                "roi": roi,
                "specimen": region["specimen"],
                "policy": POLICY_NAME,
                "result_version": RESULT_VERSION,
                "warning": (
                    "EVALUATION ONLY — retrospective information computed AFTER the decision is final. "
                    "Reference labels, errors, IoU against reference and counterfactual outcomes are never passed to "
                    "evidence extraction or the decision function and never change the replay policy."
                ),
                "reference": {
                    "fraction": reference,
                    "percent": 100.0 * reference,
                    "mask_pixels": int(truth.sum()),
                    "roi_pixels": int(truth.size),
                    "label_source": f"labels/{roi}.npy",
                    "label_note": (
                        "Starter reference annotation (approximate), binary EutecticCarbides_all (magenta) class. "
                        "Evaluation only; not used by the engine or policy."
                    ),
                },
                "actual": {
                    "policy": row["policy"],
                    "prediction_fraction": prediction,
                    "prediction_percent": 100.0 * prediction,
                    "reference_fraction": reference,
                    "reference_percent": 100.0 * reference,
                    "error_pp": float(row["error_pp"]),
                    "signed_error_pp": signed_error_pp,
                    "signed_error_note": "positive = over-estimate; negative = under-estimate (percentage points)",
                    "tolerance_pp": tolerance,
                    "wrong_stop": wrong_stop,
                    "iou": float(row["iou"]),
                    "accepted": accepted,
                    "reason": row["reason"],
                    "requested": row["requested"].split(";"),
                    "cost_proxy": float(row["cost_proxy"]),
                    "risk_at_stop_pp": float(row["risk_at_stop_pp"]),
                    "reliability_score": float(row["reliability_score"]),
                    "stop_stage": row["stop_stage"],
                    "outcome_class": outcome_class,
                    "outcome_text": outcome_text,
                    "accepted_measurement_status": "accepted (see actual.prediction_fraction)" if accepted else "withheld by policy (ABSTAIN) — prediction/error shown here are counterfactual evaluation values only",
                },
                "evidence": {
                    "low_pred": float(evidence.low_pred),
                    "se_raw": float(evidence.se_raw),
                    "se_pred": float(evidence.se_pred),
                    "se_offset": float(model.se_offset),
                    "high_pred": float(evidence.high_pred),
                    "fused_low_se": float(evidence.fused_low_se),
                    "fused_high_se": float(evidence.fused_high_se),
                    "mask_iou_low_se": float(evidence.mask_iou_low_se),
                    "mask_risk_low_se": float(evidence.mask_risk_low_se),
                    "mask_iou_high_se": float(evidence.mask_iou_high_se),
                    "mask_risk_high_se": float(evidence.mask_risk_high_se),
                    "threshold": float(model.config.mask_threshold),
                },
                "stage1_candidate": {
                    "label": "Stage-1 fused candidate (BSE-low + calibrated SE-low), as if accepted at the low gate",
                    "fraction": float(evidence.fused_low_se),
                    "percent": 100.0 * float(evidence.fused_low_se),
                    "error_pp": float(counterfactuals["METRIX_pair"]["error_pp"]),
                    "signed_error_pp": float(counterfactuals["METRIX_pair"]["signed_error_pp"]),
                    "wrong_stop_if_accepted": bool(counterfactuals["METRIX_pair"]["wrong_stop"]),
                    "was_accepted_by_policy": bool(accepted and row["stop_stage"] == "low+se"),
                },
                "stage2_candidate": {
                    "label": "Stage-2 fused candidate (BSE-high + calibrated SE-low)",
                    "fraction": float(evidence.fused_high_se),
                    "percent": 100.0 * float(evidence.fused_high_se),
                    "error_pp": float(counterfactuals["METRIX_high_pair"]["error_pp"]),
                    "signed_error_pp": float(counterfactuals["METRIX_high_pair"]["signed_error_pp"]),
                    "wrong_stop_if_accepted": bool(counterfactuals["METRIX_high_pair"]["wrong_stop"]),
                    "was_accepted_by_policy": bool(accepted and row["stop_stage"] == "high+se"),
                },
                "counterfactuals": counterfactuals,
                "threshold_counterfactual": {
                    "note": (
                        "Post-hoc retrospective sweep over the frozen threshold grid (all thresholds reported). "
                        "Frozen primary T = 0.70 is unchanged; the workbench never retunes or applies these alternatives."
                    ),
                    "grid": threshold_rows,
                },
                "assets": {
                    "reference_mask_png": f"/api/evaluation/{roi}/reference-mask.png",
                    "reference_overlay_png": f"/api/evaluation/{roi}/reference-overlay.png",
                },
            }
            self._cache[roi] = payload
            return payload

    # ------------------------------------------------------------------ reference PNG assets

    def reference_mask_png(self, roi: str) -> bytes:
        with self.lock:
            key = ("ref_mask", roi)
            if key not in self._png_cache:
                truth = self.reference_mask(roi)
                arr = np.where(truth, 255, 0).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr, mode="L").save(buf, format="PNG")
                self._png_cache[key] = buf.getvalue()
            return self._png_cache[key]

    def reference_overlay_png(self, roi: str, base_view: str = "bse_low", color: tuple[int, int, int] = (52, 211, 153), alpha: float = 0.55) -> bytes:
        """Reference mask tinted mint-green over the BSE-low observation (evaluation only)."""
        with self.lock, self.engine.lock:
            key = ("ref_overlay", f"{roi}|{base_view}")
            if key not in self._png_cache:
                truth = self.reference_mask(roi)
                base = self.engine.image_png(roi, base_view)
                img = np.asarray(Image.open(io.BytesIO(base)).convert("L"), dtype=np.float32)
                rgb = np.repeat(img[:, :, None], 3, axis=2)
                tint = np.asarray(color, dtype=np.float32)
                out = rgb.copy()
                out[truth] = (1.0 - alpha) * rgb[truth] + alpha * tint
                buf = io.BytesIO()
                Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
                self._png_cache[key] = buf.getvalue()
            return self._png_cache[key]
