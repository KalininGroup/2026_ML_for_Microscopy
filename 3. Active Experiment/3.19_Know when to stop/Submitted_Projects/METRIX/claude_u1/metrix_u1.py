"""METRIX-U1: uncertainty decomposition + bias-aware certification (experimental, Claude).

Separate from the frozen METRIX v1 engine; it *reuses* v1 fitting code read-only and
never modifies it.  Deterministic, no API key.

Observation model (per ROI i in specimen s, detector j):
    y_ij = theta_i + b_s + b_j + e_ij
Within one ROI every image-only statistic (differences y_ij - y_ik, mask IoU, threshold
sensitivity) is invariant to (theta_i, b_s) -> (theta_i + c, b_s - c).  Hence the shared
specimen bias b_s is NOT identifiable from acquired SEM views; it can only be bounded from
labelled training specimens under an exchangeability assumption.  U1 therefore reports
three separate components and refuses to certify when the training-observed shared-bias
envelope alone exceeds the tolerance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from reliable_sem.core import iou, otsu
from reliable_sem.v1 import fit_base, view_cost
from reliable_sem.v1_final import FinalConfig, fit_final_v1

METHOD_ID = "METRIX-U1"
METHOD_VERSION = "1.0.0"
DELTA = 0.05          # threshold perturbation, normalised intensity units (pre-registered)
TAU_PRIMARY = 5.0     # pp, challenge tolerance (pre-registered, not tuned)
TAU_SWEEP = (5.0, 10.0, 15.0, 20.0, 25.0)
STAGE1 = ("bse_low", "se_low")


class AccessViolation(RuntimeError):
    pass


class SequentialStore:
    """Per-ROI image accessor that only releases *requested* views and logs every read."""

    def __init__(self, roi, store):
        self.roi = roi
        self._store = store
        self._granted = set()
        self.log = []          # ordered (event, view)

    def request(self, view):
        self._granted.add(view)
        self.log.append(("request", view))

    def __call__(self, roi, view):
        if roi != self.roi:
            raise AccessViolation(f"cross-ROI read {roi}")
        if view not in self._granted:
            raise AccessViolation(f"unrequested view read: {view}")
        self.log.append(("read", view))
        return self._store(roi, view)

    @property
    def requested(self):
        return [v for e, v in self.log if e == "request"]


class GuardedStore:
    """Training-time store that refuses any image of a held-out specimen."""

    def __init__(self, store, forbidden_rois):
        self._store = store
        self._forbidden = set(forbidden_rois)

    def __call__(self, roi, view):
        if roi in self._forbidden:
            raise AccessViolation(f"held-out ROI image read during fitting: {roi}")
        return self._store(roi, view)


def guarded_labels(labels, forbidden_rois):
    forbidden = set(forbidden_rois)

    def _labels(roi):
        if roi in forbidden:
            raise AccessViolation(f"held-out label read: {roi}")
        return labels(roi)

    return _labels


# ---------------------------------------------------------------- measurement layer
def _view_measure(image, view, base, delta=DELTA):
    """Fraction, mask and threshold-perturbation half-range for one acquired view."""
    _, bright = base.parameters[view]
    a = np.asarray(image)
    t = otsu(a)
    mask = (a > t) if bright else ~(a > t)
    fr = []
    for tt in (t - delta, t + delta):
        m = a > tt
        fr.append(float((m if bright else ~m).mean()))
    return {
        "fraction": float(mask.mean()),
        "mask": mask,
        "otsu_t": float(t),
        "sens_half": 0.5 * abs(fr[0] - fr[1]),
    }


def stage_measure(meas, bse_view, se_offset):
    """Fused estimate + image-only uncertainty components for a (BSE view, SE-low) pair."""
    b = meas[bse_view]
    s = meas["se_low"]
    se_cal = float(np.clip(s["fraction"] + se_offset, 0.0, 1.0))
    fused = 0.5 * (b["fraction"] + se_cal)
    u_sens = 0.5 * (b["sens_half"] + s["sens_half"])
    u_det = 0.5 * abs(b["fraction"] - se_cal)
    return {
        "bse_view": bse_view,
        "bse_fraction": b["fraction"],
        "se_cal_fraction": se_cal,
        "fused": fused,
        "u_sens": u_sens,
        "u_det": u_det,
        "u_meas": max(u_sens, u_det),
        "mask_disagreement_D": 1.0 - iou(b["mask"], s["mask"]),
    }


# ---------------------------------------------------------------- training-only fit
@dataclass
class U1Model:
    v1: object                     # FinalV1Model fitted on all training specimens
    se_offset: float
    training_specimens: tuple
    bias_envelope: dict            # stage -> B (fraction units)
    specimen_mean_residual: dict   # stage -> {specimen: mean residual}
    median_u_meas: dict            # stage -> median training u_meas
    crossfit_records: list = field(default_factory=list)

    @property
    def base(self):
        return self.v1.base


def fit_u1(train_regions, store, labels):
    """Fit using ONLY training regions (callers pass guarded store/labels)."""
    config = FinalConfig()
    v1 = fit_final_v1(train_regions, store, labels, config)
    specimens = tuple(sorted({r["specimen"] for r in train_regions}))
    records = []
    for held in specimens:
        inner_train = [r for r in train_regions if r["specimen"] != held]
        inner_eval = [r for r in train_regions if r["specimen"] == held]
        if not inner_train:
            continue
        inner = fit_final_v1(inner_train, store, labels, config)
        for r in inner_eval:
            roi = r["roi"]
            meas = {v: _view_measure(store(roi, v), v, inner.base)
                    for v in ("bse_low", "se_low", "bse_high", "se_high")}
            truth = float(np.asarray(labels(roi), dtype=bool).mean())
            st1 = stage_measure(meas, "bse_low", inner.se_offset)
            st2 = stage_measure(meas, "bse_high", inner.se_offset)
            records.append({
                "roi": roi, "specimen": held, "truth": truth,
                "res_stage1": truth - st1["fused"], "res_stage2": truth - st2["fused"],
                "u_meas_stage1": st1["u_meas"], "u_meas_stage2": st2["u_meas"],
                "res_bse_low": truth - meas["bse_low"]["fraction"],
                "res_bse_high": truth - meas["bse_high"]["fraction"],
                "res_se_cal": truth - st1["se_cal_fraction"],
                "res_se_high_cal": truth - float(np.clip(meas["se_high"]["fraction"] + inner.se_offset, 0, 1)),
            })
    env, smr, med = {}, {}, {}
    for stage in ("stage1", "stage2"):
        means = {}
        for sp in specimens:
            vals = [x[f"res_{stage}"] for x in records if x["specimen"] == sp]
            if vals:
                means[sp] = float(np.mean(vals))
        smr[stage] = means
        env[stage] = float(max(abs(v) for v in means.values())) if means else float("inf")
        med[stage] = float(np.median([x[f"u_meas_{stage}"] for x in records])) if records else float("inf")
    return U1Model(v1, float(v1.se_offset), specimens, env, smr, med, records)


# ---------------------------------------------------------------- sequential inference
def infer_u1(region, seq, model, tau_pp=TAU_PRIMARY):
    """Sequential U1 decision.  ``seq`` is a SequentialStore; labels are never available."""
    tau = tau_pp / 100.0
    roi = region["roi"]
    trace = []
    meas = {}
    for v in STAGE1:
        seq.request(v)
        meas[v] = _view_measure(seq(roi, v), v, model.base)
    cost = sum(view_cost(region, v) for v in STAGE1)
    st = stage_measure(meas, "bse_low", model.se_offset)
    B = model.bias_envelope["stage1"]
    H = B + st["u_meas"]
    trace.append(f"stage1 f={st['fused']:.4f} u_sens={st['u_sens']:.4f} u_det={st['u_det']:.4f} "
                 f"B_train={B:.4f} H={H:.4f} tau={tau:.3f}")
    stage = "stage1"
    action, reason = None, None
    if H <= tau:
        action, reason = "ACCEPT", "certified_stage1"
    else:
        # decision-changing value of information, predicted from training only
        pred_H2 = model.bias_envelope["stage2"] + model.median_u_meas["stage2"]
        trace.append(f"VOI bse_high: predicted H'={pred_H2:.4f} (B_high={model.bias_envelope['stage2']:.4f}"
                     f" + median u_meas'={model.median_u_meas['stage2']:.4f})")
        if pred_H2 <= tau:
            seq.request("bse_high")
            meas["bse_high"] = _view_measure(seq(roi, "bse_high"), "bse_high", model.base)
            cost += view_cost(region, "bse_high")
            st = stage_measure(meas, "bse_high", model.se_offset)
            B = model.bias_envelope["stage2"]
            H = B + st["u_meas"]
            stage = "stage2"
            trace.append(f"stage2 f={st['fused']:.4f} u_meas={st['u_meas']:.4f} B={B:.4f} H={H:.4f}")
            if H <= tau:
                action, reason = "ACCEPT", "certified_stage2"
        if action is None:
            action = "ABSTAIN"
            reason = ("shared_bias_envelope_exceeds_tolerance" if B > tau / 2
                      else "measurement_sensitivity_exceeds_tolerance")
    lo = float(np.clip(st["fused"] - H, 0, 1))
    hi = float(np.clip(st["fused"] + H, 0, 1))
    lo_m = float(np.clip(st["fused"] - st["u_meas"], 0, 1))
    hi_m = float(np.clip(st["fused"] + st["u_meas"], 0, 1))
    trace.append(f"{action}: {reason}")
    return {
        "method": METHOD_ID, "roi": roi, "specimen": region["specimen"], "tau_pp": tau_pp,
        "action": action, "accepted": action == "ACCEPT", "reason": reason, "stage": stage,
        "estimate": st["fused"], "bse_fraction": st["bse_fraction"], "se_cal_fraction": st["se_cal_fraction"],
        "u_sens_pp": 100 * st["u_sens"], "u_det_pp": 100 * st["u_det"], "u_meas_pp": 100 * st["u_meas"],
        "bias_envelope_pp": 100 * B, "half_width_pp": 100 * H,
        "interval_lo": lo, "interval_hi": hi, "meas_interval_lo": lo_m, "meas_interval_hi": hi_m,
        "mask_disagreement_D": st["mask_disagreement_D"],
        "shared_bias_status": "NON-IDENTIFIABLE from acquired views; training-observed envelope only (n_spec=%d)"
                              % len(model.training_specimens),
        "requested": ";".join(seq.requested), "cost_proxy": float(cost), "n_acquisitions": len(seq.requested),
        "access_log": ";".join(f"{e}:{v}" for e, v in seq.log), "trace": " | ".join(trace),
    }
