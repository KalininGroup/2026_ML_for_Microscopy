"""Full-stack estimates and the failed selective-display test, kept separate from scalar reports."""
import math
from pathlib import Path

import numpy as np

from .. import inputs
from ..integrity import numeric
from . import correction, features, observation
from ._pins import PINS

HERE = Path(__file__).resolve().parent
VIEWS = ("weighted", "physical3", "linear", "adaptive", "switched")


def rank_tiles(vectors, forest):
    """The model predicts the log of an upper quantile of normalized worst-pixel error."""
    if vectors.shape != (49, 56) or not np.isfinite(vectors).all():
        raise ValueError("Expected 56 finite inputs for each of 49 tiles.")
    y = np.full(49, float(forest["bias"]))
    if len(forest["trees"]) != 65:
        raise ValueError("Wrong upper-error model.")
    for tree in forest["trees"]:
        for j, x in enumerate(vectors.astype(float, copy=False)):
            z = tree[0]
            while len(z) == 4:
                k, threshold, left, right = z
                z = tree[left if x[k] <= threshold else right]
            y[j] += z[0]
    if not np.isfinite(y).all():
        raise ArithmeticError("Invalid upper-error ranking.")
    return y.reshape(7, 7)


def diagnose(raw, *, confirmed=False, ramp_bound_mrad=None):
    """Compute illustrations only. Nothing in this computation licenses an external map."""
    if confirmed is not True:
        raise ValueError("Confirm that this is a compatible simulation of registered, signed pairs.")
    if (ramp_bound_mrad is None or not math.isfinite(ramp_bound_mrad)
            or not 0 <= ramp_bound_mrad <= 10):
        raise ValueError("Independent horizontal ramp support between 0 and 10 mrad is required.")
    y = inputs.stack(raw)
    if y.max() >= 65535 or (np.ptp(y, axis=(-1, -2)) == 0).any():
        raise ValueError("The motion study needs unsaturated frames with visible spatial variation.")
    doc = numeric(HERE, "coefficients.json", PINS)
    forest = numeric(HERE, "upper.json", PINS)
    weights = {key: np.asarray(doc[key], float) for key in ("linear", "adaptive")}
    if weights["linear"].shape != (14,) or weights["adaptive"].shape != (61,):
        raise ValueError("Unexpected temporal model dimensions.")
    p, f, information, _ = observation.observe(y)
    if not np.isfinite(information) or information <= 1e-10:
        raise ValueError("Insufficient measured sideband information.")
    # Replication here preserves the study's numerical batch convention only.
    # There is exactly one input history and one decision.
    def copies(x):
        return np.repeat(x[None], 20, axis=0)
    history = dict(readouts=copies(p.astype("f4")), features=copies(f.astype("f4")),
                   info=np.full(20, information))
    obs, controls, change = features.physical(history)
    estimates = correction.deploy(obs, controls, weights)
    chosen = "adaptive" if change[0] > doc["cutoff"] else "weighted"
    estimates["switched"] = estimates[chosen]
    _, vectors = features.terms(dict(obs, p=estimates["adaptive"]))
    scores = rank_tiles(vectors[0], forest)
    order = np.argsort(scores.ravel(), kind="stable")
    ranks = np.argsort(order).reshape(7, 7) + 1
    outputs = {name: estimates[name][0].astype(float) for name in VIEWS}
    for key in VIEWS:
        outputs[key + "_gradient_yx"] = np.stack(np.gradient(outputs[key]))
    outputs.update(log_error_score=scores, rank=ranks,
                   approved_tiles=np.zeros((7, 7), dtype=bool))
    if not all(np.isfinite(a).all() for a in outputs.values()):
        raise ArithmeticError("Nonfinite motion estimate.")
    note = dict(
        decision="withhold", status="simulation_diagnostic_only", authorized_tiles=0,
        object_frames=16, reference_frames=16, total_frames=32, new_exposures=0,
        phase_units="rad", gradient_units="rad per pixel", interior="[8:120, 8:120]",
        information=float(information), meets_floor48=bool(information >= 48),
        meets_floor96=bool(information >= 96), ramp_bound_mrad=ramp_bound_mrad,
        switch_uses=chosen, observed_change_score=float(change[0]), cutoff=doc["cutoff"],
        reason="No method qualified for the four-condition display. Ranks are not probabilities.",
    )
    return outputs, note


def known_target(outputs, target):
    """Truth-only diagnostic. Never called while estimating the field or ranking tiles."""
    truth = inputs.phase(target)
    findings = {}
    for key in VIEWS:
        err = outputs[key] - truth
        err -= err.mean()
        gy, gx = np.gradient(err)
        ramp = .010 * np.abs(np.arange(128)-63.5) / 64
        loss = np.maximum.reduce(((np.abs(err) + ramp) / .080,
                                  (np.abs(gx) + .010/64) / .016,
                                  np.abs(gy) / .016))
        maximum = features.tiles(loss).max(-1).reshape(7, 7)
        findings[key] = maximum
    return findings
