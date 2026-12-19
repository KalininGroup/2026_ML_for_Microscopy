"""Causal advisory replay. This module has no generator, training or grading code."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import math

import numpy as np

from .protocol import CALIBRATION, ROOT, Refusal, checked, clock, provenance, require
from .records import validate


@lru_cache(maxsize=3)
def _calibration(program, announcement):
    key = f"{program}_{announcement}"
    digest = provenance()["calibration_sha256"][key]
    payload = checked(ROOT / "calibration" / (key + ".npz"), digest)
    with np.load(BytesIO(payload), allow_pickle=False) as source:
        result = {k: source[k] for k in source.files}
    for array in result.values():
        array.setflags(write=False)
    return result


def prepare(profile, program, announcement_s):
    """Preload numerical modules and one calibration before a packet arrives.

    This does not score a marker, fit a prior or establish a latency guarantee.
    Retain the same Python process to benefit from the in-memory calibration.
    """
    plan = clock(profile, program, announcement_s)
    from .frozen import bayes12, infer, onset6, prefix_guard, readout6, reorder12
    _calibration(program, announcement_s)
    return plan.summary()


def _thermal(allowed, plan):
    """Match detect12.priors, with only the released thermometer prefix in scope."""
    from .frozen import onset6, posterior, process
    calibration = _calibration(plan.program, plan.announcement_s)
    # This extends the last *observed* values to the required model width.
    # It does not extend the evidence window passed to onset6.condition.
    padded = np.pad(allowed, ((0, 268-len(allowed)), (0, 0)), mode="edge")
    state = posterior.state(process.measured(padded), plan.announcement_s, "learned", calibration)
    return onset6.condition(state, allowed, plan.announcement_s, calibration, mode="thermal")


def _above(score, threshold):
    require(math.isfinite(score) and math.isfinite(threshold), "Nonfinite score or threshold")
    return bool(score > threshold)


class _Ledger:
    """One attempt. Only the public clock, fitted survey and released readings persist."""

    def __init__(self, plan, survey):
        from .frozen import readout6
        self.plan = plan
        self.survey_fit, _ = readout6.read(None, survey)
        require(self.survey_fit is not None, "Survey profile fit failed. Check marker shape and scale")
        self.centers, self.xyz, self.rates = [], [], []
        self.counts = tuple(v.samples for v in plan.visits)

    def add(self, raw):
        from .frozen import prefix_guard, reorder12
        j = len(self.centers)
        v = self.plan.visits[j]
        ids = self.plan.addresses[j]
        xyz, rate = reorder12.read(v, raw, self.survey_fit, ids)
        require(xyz is not None and np.isfinite(xyz).all(), f"Marker fit failed at visit {j}")
        require(rate is not None and math.isfinite(rate.value),
                f"Velocity cannot be resolved at visit {j}")
        self.centers.append(v.center)
        self.xyz.append(xyz)
        self.rates.append(rate)
        prefix_guard.require_prefix(
            self.plan.visits, self.plan.visits[:j+1], [max(96, v.release)],
            self.centers, list(range(j+1)), self.rates)

    def score(self, sensors):
        from .frozen import bayes12
        j = len(self.centers)-1
        tick = self.plan.releases[j]
        require(j >= 1 and sensors.shape == (tick, 4),
                "Exactly the thermometer readings through release minus one are required")
        local = _thermal(sensors, self.plan)
        args = (local, self.centers, self.xyz, np.array([tick], int),
                list(range(j+1)), self.rates)
        rule = self.plan.rule
        require(rule.score == "bayes", "No signed detector is available for this schedule")
        evidence = bayes12.score(*args, mode="onset", visit_samples=self.counts)
        return float(evidence), {}


def refusal(reason, looks=()):
    """An invalid input or failed fit must not be interpreted as a negative test."""
    first = next((row["issue_s"] for row in looks if row["crossed"]), None)
    detail = ("Preserve the earlier warning and independently check the marker." if first is not None
              else "Do not infer stability. Verify the marker and the acquisition record independently.")
    return dict(calibration=CALIBRATION, status="REFUSED", reason=str(reason),
                recommendation=detail, first_alert_s=first, looks=list(looks))


def _run(data, readings):
    packet = validate(data)
    from .frozen.prefix_guard import sensor_prefix
    plan = packet.plan
    rule = plan.rule
    public = plan.summary()
    ledger = _Ledger(plan, packet.survey)
    ledger.add(packet.markers[0])
    for j in range(1, packet.looks+1):
        # No future marker, thermal sample, or true event time is passed across
        # this boundary. Do not revisit an earlier score after a later release.
        ledger.add(packet.markers[j])
        allowed = sensor_prefix(packet.sensors, plan.releases[j])
        score, diagnostic = ledger.score(allowed)
        crossed = _above(score, rule.threshold)
        view = public["visits"][j].copy()
        view.update(evidence=score, margin=score-rule.threshold, crossed=crossed,
                    signed_rate_nm_per_s=float(ledger.rates[-1].value),
                    marker_xyz_relative_to_survey_nm=ledger.xyz[-1].tolist(),
                    **diagnostic)
        readings.append(view)

    first = next((v["issue_s"] for v in readings if v["crossed"]), None)
    if first is not None:
        status = "CHECK_REFERENCE"
        advice = ("Request an independent marker check before trusting the reference. "
                  "A threshold crossing does not identify the cause.")
    elif packet.looks < len(plan.visits)-1:
        status = "NO_CROSSING_YET"
        advice = (f"Review the next scheduled release at {plan.releases[packet.looks+1]} s. "
                  "The current result cannot certify a stable reference.")
    else:
        status = "NO_CROSSING"
        advice = ("No scheduled look crossed the simulated threshold. "
                  "Use an independent marker check when missed motion would matter.")
    return dict(profile=rule.profile, policy=rule.name, calibration=CALIBRATION,
                program=plan.program, announcement_s=plan.announcement_s,
                evidence_kind="natural log Bayes factor", comparison=">",
                threshold=rule.threshold, first_alert_s=first, status=status,
                recommendation=advice, looks=readings,
                timing="Modeled issue times include 0.10 s processing. No instrument action is taken.")


def advise(data):
    """Return a JSON-safe report or a visible refusal for one complete prefix.

    Use the mapping returned by load(), or populate packet_grid() with one's
    own data. A new ledger is created on every call. First alarms persist.
    """
    readings = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            return _run(data, readings)
    except Refusal as error:
        return refusal(error, readings)
    except (ValueError, TypeError, KeyError, OverflowError, FloatingPointError,
            IndexError, AssertionError, np.linalg.LinAlgError) as error:
        return refusal(f"Input or model calculation invalid ({type(error).__name__}). "
                       "Check the data format, marker visibility and physical units.", readings)
