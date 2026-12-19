"""Study 13B adapter for the historical release-gated Bayesian reader.

The public announcement picks one of two immutable schedules. The score and
threshold are fixed before any observation arrives. A reported time allowance
describes the acquisition plan only. No actual response or fault label is read.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
from threading import RLock

from . import engine, protocol, records
from .protocol import Refusal, checked, require


PROFILE = "13B"
RULE = protocol.Rule(PROFILE, "conditional", "bayes", 1.5914525133804835,
                     (62, 108), route="triangle", special_144=49)
ROOT_DIGEST = "f4b41dfb4e7c6e4dd7c947162dbf62ec54137e3998b1cef9f442cb4ae5410957"
SOURCE_DIGEST = "60a431edf6c4689b86d486374e956937d164645af82581f012a2ff2f84082590"
_LOCK = RLock()
RATE_LIMIT = (
    "Simulated 0.12 nm/s ramps and sweeps met the full warning test on 418–422 of "
    "512 holders per condition. At 0.06 nm/s, only 90 of 512 ramps without detector "
    "lag and 108 of 512 with lag met it. The apparent rate includes thermal motion. "
    "Slow or different faults can be missed."
)
INTERPRETATION = (
    "A crossing requests a check. The data supply no independent fault time, so "
    "the reader cannot classify the warning as timely or verify an intervention."
)


@lru_cache(maxsize=1)
def _verify():
    """Check the signed profile and original shared numerical dependencies."""
    meta = json.loads(checked(protocol.ROOT / "sources13.json", SOURCE_DIGEST))
    shared = protocol.provenance()
    require(meta["original_complete_sha256"] == ROOT_DIGEST
            and meta["threshold"] == RULE.threshold
            and (meta["arm"], meta["score"], meta["route"]) == (RULE.arm, RULE.score, RULE.route)
            and tuple(meta["seams"]) == RULE.rows
            and tuple(meta["seams_144"]) == RULE.seams(144),
            "13B rule differs from the archived operating point")
    require(meta["study_source"]["bayes12.py"] ==
            shared["numerical_sources"]["bayes12.py"]["study_sha256"]
            and all(meta["study_source"][k] == shared["study_source"][k]
                    for k in ("plans.json", "priors.npz")),
            "13B no longer matches the shared numerical model")


@contextmanager
def _activate():
    """Keep the shared clock registry unchanged outside an explicit 13B call."""
    _verify()
    with _LOCK:
        installed = PROFILE in protocol.RULES
        require(protocol.RULES.setdefault(PROFILE, RULE) == RULE, "Conflicting 13B definition")
        try:
            yield
        finally:
            if not installed:
                del protocol.RULES[PROFILE]


def _check_packet(data):
    require(hasattr(data, "get") and records._scalar("profile", data.get("profile")) == PROFILE,
            "Use a 13B packet for this reader. Historical 12B files use reader.py.")


def _opportunity(path, look):
    # The common numerical runner already locates the first complete zero-based
    # row at or after issue + 2 s. Flyback contributes to wall time only.
    row = look["next_row_after_2s"]
    remaining = 128-row if row is not None else 0
    wall = look["seconds_from_next_row_to_last_sample"]
    look.update(
        assumed_response_s=2.,
        remaining_specimen_addresses_from_next_row=128*remaining,
        trace_dwell_from_next_row_s=float(path.width*remaining),
        wall_time_gate_available=bool(wall is not None and wall >= 20.),
        extra_delay_before_losing_next_row_s=(
            float(path.row_clock()[row]-look["issue_s"]-2.) if row is not None else None),
    )


@_activate()
def schedule(program, announcement_s, *, preload=False):
    """Return the public 13B clock. Optionally preload the matching calibration."""
    plan = protocol.clock(PROFILE, program, announcement_s)
    if preload:
        engine.prepare(PROFILE, program, announcement_s)
    report = plan.summary()
    for row in report["visits"][1:]:
        _opportunity(plan.path, row)
    report.update(threshold=RULE.threshold, comparison=">", applicability=RATE_LIMIT,
                  interpretation=INTERPRETATION)
    return report


@_activate()
def packet_grid(program, announcement_s, looks=2):
    """Allocate the exact route and blank measurement slots for this schedule."""
    return protocol.packet_grid(PROFILE, program, announcement_s, looks=looks)


@_activate()
def load(path):
    """Read and validate a 13B NPZ or CSV packet. Raises Refusal on bad input."""
    data = records.load(path)
    _check_packet(data)
    return data


@_activate()
def prefix(data, looks):
    """Copy a shorter released history, with no access to later inputs in scoring."""
    _check_packet(data)
    return records.prefix(data, looks)


def advise(data):
    """Report the first warning, signed rate estimates, and per-look clock limits."""
    try:
        with _activate():
            _check_packet(data)
            out = engine.advise(data)
            if out["looks"]:
                plan = protocol.clock(PROFILE, records._scalar("program", data["program"]),
                                      records._scalar("announcement_s", data["announcement_s"]))
                for row in out["looks"]:
                    _opportunity(plan.path, row)
    except (Refusal, KeyError, TypeError, ValueError, OverflowError) as error:
        out = engine.refusal(error)
    out.update(profile=PROFILE, applicability=RATE_LIMIT, interpretation=INTERPRETATION)
    return out
