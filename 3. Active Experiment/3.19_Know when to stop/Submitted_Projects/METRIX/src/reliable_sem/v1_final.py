"""Frozen METRIX v1 procedure: cross-detector evidence, reliability and stopping.

Design choice from training-only inner validation (see docs/v1-freeze.md):

* Otsu threshold per view with polarity fitted on training ROIs only.
* BSE fractions are left uncalibrated; the low-cost SE fraction receives an
  additive offset fitted on specimen-held-out cross-fitted training records.
* A cheap ``se_low`` observation is paired with ``bse_low``.  The fused
  fraction is their mean.  Cross-detector mask disagreement is the reliability
  signal.  Gross disagreement triggers the expensive ``bse_high`` view; if
  disagreement persists, the region is flagged as unreliable (abstained).
* No label is ever passed to evidence extraction or decision functions.

The module is intentionally independent of any LLM/API so the primary result
is deterministic and reproducible without an API key.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .core import iou
from .v1 import NormalizedStore, fit_base, view_cost

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")


@dataclass(frozen=True)
class FinalConfig:
    """Frozen configuration for METRIX v1 (selected on training folds only)."""

    method: str = "otsu"
    se_offset: bool = True
    mask_threshold: float = 0.70
    escalate: bool = True
    abstain: bool = True


@dataclass
class FinalEvidence:
    """Label-free evidence extracted for one ROI from its registered views."""

    roi: str
    specimen: str
    low_pred: float
    se_raw: float
    se_pred: float
    high_pred: float
    fused_low_se: float
    fused_high_se: float
    mask_iou_low_se: float
    mask_risk_low_se: float
    mask_iou_high_se: float
    mask_risk_high_se: float
    low_cost: float
    se_cost: float
    high_cost: float
    low_mask: np.ndarray
    se_mask: np.ndarray
    high_mask: np.ndarray


class FinalV1Model:
    """Frozen estimator + calibration + cross-detector reliability policy."""

    def __init__(self, config, base, se_offset, training_specimens):
        self.config = config
        self.base = base
        self.se_offset = float(se_offset)
        self.training_specimens = set(training_specimens)

    def _se_fraction(self, raw_fraction):
        if self.config.se_offset:
            return float(np.clip(raw_fraction + self.se_offset, 0.0, 1.0))
        return float(raw_fraction)

    def evidence(self, region, store):
        """Extract evidence using only images from the region; labels never enter."""
        roi = region["roi"]
        low_mask = self.base.predict_mask(store(roi, "bse_low"), "bse_low")
        se_mask = self.base.predict_mask(store(roi, "se_low"), "se_low")
        high_mask = self.base.predict_mask(store(roi, "bse_high"), "bse_high")
        low_pred = float(low_mask.mean())
        se_raw = float(se_mask.mean())
        se_pred = self._se_fraction(se_raw)
        high_pred = float(high_mask.mean())
        low_se_iou = iou(low_mask, se_mask)
        high_se_iou = iou(high_mask, se_mask)
        return FinalEvidence(
            roi=roi,
            specimen=region["specimen"],
            low_pred=low_pred,
            se_raw=se_raw,
            se_pred=se_pred,
            high_pred=high_pred,
            fused_low_se=0.5 * (low_pred + se_pred),
            fused_high_se=0.5 * (high_pred + se_pred),
            mask_iou_low_se=float(low_se_iou),
            mask_risk_low_se=float(1.0 - low_se_iou),
            mask_iou_high_se=float(high_se_iou),
            mask_risk_high_se=float(1.0 - high_se_iou),
            low_cost=view_cost(region, "bse_low"),
            se_cost=view_cost(region, "se_low"),
            high_cost=view_cost(region, "bse_high"),
            low_mask=low_mask,
            se_mask=se_mask,
            high_mask=high_mask,
        )


def _crossfit_records(regions, store, labels, config):
    """Return raw single-view fractions from specimen-held-out training models."""
    specimens = sorted({r["specimen"] for r in regions})
    records = []
    if len(specimens) >= 2:
        for held_in in specimens:
            inner_train = [r for r in regions if r["specimen"] != held_in]
            inner_eval = [r for r in regions if r["specimen"] == held_in]
            if not inner_train:
                continue
            base = fit_base(inner_train, store, labels, config.method)
            for region in inner_eval:
                roi = region["roi"]
                raw = {
                    view: float(base.predict_mask(store(roi, view), view).mean())
                    for view in VIEWS
                }
                records.append({"region": region, "raw": raw})
    else:
        base = fit_base(regions, store, labels, config.method)
        for region in regions:
            roi = region["roi"]
            raw = {
                view: float(base.predict_mask(store(roi, view), view).mean())
                for view in VIEWS
            }
            records.append({"region": region, "raw": raw})
    return records


def fit_final_v1(regions, store, labels, config=None):
    """Fit METRIX v1 using training regions only.

    SE additive offset and BSE polarity are learned from cross-fitted training
    records when at least two training specimens exist, otherwise in-sample on
    the single training specimen (inner loop only).
    """
    config = config or FinalConfig()
    if config.method != "otsu":
        raise ValueError("Frozen v1 uses the Otsu base only")
    specimens = sorted({r["specimen"] for r in regions})
    truths = {r["roi"]: float(np.asarray(labels(r["roi"]), dtype=bool).mean()) for r in regions}
    records = _crossfit_records(regions, store, labels, config)
    if config.se_offset:
        residuals = [
            truths[record["region"]["roi"]] - record["raw"]["se_low"]
            for record in records
        ]
        se_offset = float(np.mean(residuals)) if residuals else 0.0
    else:
        se_offset = 0.0
    final_base = fit_base(regions, store, labels, config.method)
    return FinalV1Model(config, final_base, se_offset, specimens)


def decide_final(evidence, config=None):
    """Sequential policy on label-free FinalEvidence.

    Sequence: always acquire ``bse_low`` then cheap ``se_low``.  If their masks
    agree within ``mask_threshold`` (disagreement <= threshold), stop and
    accept the fused low+SE fraction.  Otherwise acquire ``bse_high``; accept
    only if high+SE masks agree, else abstain when configured.
    """
    config = config or FinalConfig()
    requested = ["bse_low", "se_low"]
    cost = evidence.low_cost + evidence.se_cost
    if evidence.mask_risk_low_se <= config.mask_threshold:
        return {
            "prediction_fraction": evidence.fused_low_se,
            "mask_view": "low",
            "accepted": True,
            "reason": "accept_low_se_mask_agree",
            "requested": ";".join(requested),
            "cost_proxy": float(cost),
            "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
            "reliability_score": 1.0 - evidence.mask_risk_low_se,
            "stop_stage": "low+se",
        }
    if not config.escalate:
        accepted = not config.abstain
        return {
            "prediction_fraction": evidence.fused_low_se,
            "mask_view": "low",
            "accepted": bool(accepted),
            "reason": "accept_low_se_mask_disagree"
            if accepted
            else "abstain_low_se_mask_disagree",
            "requested": ";".join(requested),
            "cost_proxy": float(cost),
            "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
            "reliability_score": 1.0 - evidence.mask_risk_low_se,
            "stop_stage": "low+se",
        }
    requested.append("bse_high")
    cost += evidence.high_cost
    high_agrees = evidence.mask_risk_high_se <= config.mask_threshold
    accepted = high_agrees or (not config.abstain)
    return {
        "prediction_fraction": evidence.fused_high_se,
        "mask_view": "high",
        "accepted": bool(accepted),
        "reason": "accept_high_se_mask_agree"
        if high_agrees
        else ("accept_high_se_mask_disagree"
              if accepted
              else "abstain_high_se_mask_disagree"),
        "requested": ";".join(requested),
        "cost_proxy": float(cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_high_se,
        "reliability_score": 1.0 - evidence.mask_risk_high_se,
        "stop_stage": "high+se",
    }


def fixed_low_decision(evidence):
    return {
        "prediction_fraction": evidence.low_pred,
        "mask_view": "low",
        "accepted": True,
        "reason": "fixed_low",
        "requested": "bse_low",
        "cost_proxy": float(evidence.low_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
        "reliability_score": 1.0 - evidence.mask_risk_low_se,
        "stop_stage": "low",
    }


def fixed_high_decision(evidence):
    return {
        "prediction_fraction": evidence.high_pred,
        "mask_view": "high",
        "accepted": True,
        "reason": "fixed_high",
        "requested": "bse_low;bse_high",
        "cost_proxy": float(evidence.low_cost + evidence.high_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_high_se,
        "reliability_score": 1.0 - evidence.mask_risk_high_se,
        "stop_stage": "high",
    }


def pair_fusion_decision(evidence):
    return {
        "prediction_fraction": evidence.fused_low_se,
        "mask_view": "low",
        "accepted": True,
        "reason": "pair_fusion_always_accept",
        "requested": "bse_low;se_low",
        "cost_proxy": float(evidence.low_cost + evidence.se_cost),
        "risk_at_stop_pp": 100.0 * evidence.mask_risk_low_se,
        "reliability_score": 1.0 - evidence.mask_risk_low_se,
        "stop_stage": "low+se",
    }


def decision_mask(evidence, decision):
    if decision["mask_view"] == "low":
        return evidence.low_mask
    if decision["mask_view"] == "high":
        return evidence.high_mask
    return evidence.se_mask


def evaluate_final_decision(policy_name, evidence, decision, truth_mask, tolerance_pp=5.0):
    truth = np.asarray(truth_mask, dtype=bool)
    reference = float(truth.mean())
    prediction = float(decision["prediction_fraction"])
    error_pp = 100.0 * abs(prediction - reference)
    return {
        "policy": policy_name,
        "specimen": evidence.specimen,
        "roi": evidence.roi,
        "prediction_fraction": prediction,
        "reference_fraction": reference,
        "error_pp": error_pp,
        "iou": iou(decision_mask(evidence, decision), truth),
        "accepted": bool(decision["accepted"]),
        "reason": decision["reason"],
        "requested": decision["requested"],
        "cost_proxy": float(decision["cost_proxy"]),
        "risk_at_stop_pp": float(decision["risk_at_stop_pp"]),
        "reliability_score": float(decision["reliability_score"]),
        "stop_stage": decision.get("stop_stage", ""),
        "wrong_stop": bool(
            decision["accepted"] and error_pp > tolerance_pp
        ),
        "low_pred": evidence.low_pred,
        "se_raw": evidence.se_raw,
        "se_pred": evidence.se_pred,
        "high_pred": evidence.high_pred,
        "fused_low_se": evidence.fused_low_se,
        "fused_high_se": evidence.fused_high_se,
        "mask_iou_low_se": evidence.mask_iou_low_se,
        "mask_risk_low_se": evidence.mask_risk_low_se,
        "mask_iou_high_se": evidence.mask_iou_high_se,
        "mask_risk_high_se": evidence.mask_risk_high_se,
    }


def config_dict(config):
    return asdict(config)
