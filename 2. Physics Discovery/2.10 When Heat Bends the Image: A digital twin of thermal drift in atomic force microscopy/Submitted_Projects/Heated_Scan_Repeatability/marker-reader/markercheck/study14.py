"""Study 14B advisory reader. No instrument, simulator, fitting or assessment API.

All detector inputs are released heights, the four-channel thermometer prefix
and a public acquisition plan. The capped schedule changes both pixel times
and visit midpoints. It cannot share 12B/13B release validation or thresholds.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from . import engine, protocol, records
from .protocol import Refusal, checked, require


PROFILE = "14B"
RULE = protocol.Rule(PROFILE, "cap2", "fusion", 1.4855619804753086,
                     (62, 107), route="triangle", special_144=50)
ROOT_DIGEST = "f2d3d99086e42c60e4ddc19dea1f61e0fd4d5f55646eaf3645dd2a989e49bde5"
SOURCE_DIGEST = "ac96aaf50e5c7fd6f775cec37728ad320bd5e6124fba795ea02b4955c5805160"
SCORE_KIND = "lag-aware thermal profile score"
RESTART = (
    "A restart step can imitate motion. If contact, timing or height continuity is "
    "uncertain, set this result aside and verify the reference independently."
)
LIMIT = (
    "At 0.06 nm/s, continuous ramps met the full warning criterion on 435/576 "
    "simulated holders without lag and 423/576 with lag. Both missed the 80% target."
)


@lru_cache(maxsize=1)
def _verify():
    meta = json.loads(checked(protocol.ROOT / "sources14.json", SOURCE_DIGEST))
    shared = protocol.provenance()
    require(meta["original_complete_sha256"] == ROOT_DIGEST
            and meta["threshold"] == RULE.threshold
            and (meta["arm"], meta["score"], meta["route"]) == (RULE.arm, RULE.score, RULE.route)
            and tuple(meta["seams"]) == RULE.rows and tuple(meta["seams_144"]) == RULE.seams(144),
            "14B definition differs from the archived operating point")
    for name, record in meta["numerical_sources"].items():
        checked(protocol.ROOT / "frozen14" / name, record["packaged_sha256"])
    require(all(meta["study_source"][k] == shared["study_source"][k]
                for k in ("plans.json", "priors.npz")), "Wrong frozen calibration for 14B")


@lru_cache(maxsize=12, typed=True)
def _clock(program, announcement):
    _verify()
    require(type(program) is str and program in protocol.PROGRAMS, "Unknown 14B heating program")
    require(type(announcement) is int and announcement in protocol.ANNOUNCEMENTS,
            "Expected a publicly announced heater switch of 116, 144, 168 or 196 seconds")
    from .frozen import design12, schedule
    from .frozen14 import gap14
    base = schedule.Path(80, RULE.rows, 272)
    path = gap14.clock((RULE.arm, RULE.rows, RULE.route), base, announcement)
    require(path.seams == RULE.seams(announcement) and path.check().shape == (128, 128),
            "Invalid 14B specimen timing")
    visits = path.visits()
    ids = tuple(design12.route(v, j, RULE.route).copy() for j, v in enumerate(visits))
    require(tuple(map(len, ids)) == (961, 496, 465)
            and np.array_equal(np.sort(np.concatenate(ids[1:])), np.arange(961)),
            "Incomplete 14B marker coverage")
    for address in ids:
        address.setflags(write=False)
    releases = tuple(v.release for v in visits)
    require(releases == (89, 165 if announcement == 144 else 179, 241),
            "Wrong 14B release schedule")
    return protocol.Clock(RULE, program, announcement, path, visits, ids, releases)


def _public(plan):
    report = plan.summary()
    starts = plan.path.row_clock()
    final = report["last_specimen_sample_s"]
    distance_um = 0.
    for v, entry in zip(plan.visits, report["visits"], strict=True):
        interval = np.diff(v.pixels)
        ids = plan.addresses[entry["visit"]]
        xy = np.column_stack((ids % 31, ids // 31))
        moves = np.linalg.norm(np.diff(xy, axis=0), axis=1)*protocol.PITCH_NM
        entry.update(center_s=float(v.center), max_interval_ms=float(1000*interval.max()),
                     max_step_nm=float(moves.max()), active_marker_read_s=float(v.duration),
                     sample_span_s=float(v.pixels[-1]-v.pixels[0]),
                     extended_intervals=int(np.count_nonzero(interval > protocol.SLOT_S+.005)))
        if not entry["visit"]:
            continue
        distance_um += float(moves.sum()/1000.)
        # The elapsed-time margin is distinct from the time before the
        # response would miss this row. One additional row changes the gate.
        row = entry["next_row_after_2s"]
        require(row is not None and row < 127, "No complete row for the modeled response")
        wall = entry["seconds_from_next_row_to_last_sample"]
        entry.update(
            assumed_response_s=2., next_row_start_s=float(starts[row]),
            addresses_from_next_row=(128-row)*128,
            trace_from_next_row_s=float((128-row)*plan.path.width),
            wall_margin_above_20s_s=float(wall-20.),
            additional_delay_before_losing_row_s=float(starts[row]-entry["issue_s"]-2.),
            wall_if_one_row_later_s=float(final-starts[row+1]),
        )
    report.update(threshold=RULE.threshold, comparison=">", evidence_kind=SCORE_KIND,
                  in_scan_marker_travel_um=distance_um, trace_per_line_s=float(plan.path.width),
                  specimen_trace_s=float(128*plan.path.width), total_elapsed_s=272,
                  paid_addresses=19267, applicability=LIMIT, restart_risk=RESTART)
    return report


def schedule(program, announcement_s, *, preload=False):
    """Describe the public clock. Loading the calibration needs no measured values."""
    plan = _clock(program, announcement_s)
    if preload:
        from .frozen import infer, onset6, readout6, reorder12
        from .frozen14 import fusion13, prefix_guard
        engine._calibration(program, announcement_s)
    return _public(plan)


def packet_grid(program, announcement_s, looks=2):
    """Blank 14B input packet, with the planned order and actual nonuniform clock."""
    plan = _clock(program, announcement_s)
    require(type(looks) is int and looks in (1, 2), "Choose one or two released looks")
    times = np.concatenate([v.pixels for v in plan.visits[:looks+1]])
    end = plan.releases[looks]
    return dict(profile=PROFILE, program=program, announcement_s=announcement_s,
                pitch_nm=protocol.PITCH_NM, release_s=np.array(plan.releases[:looks+1]),
                marker_address=np.concatenate(plan.addresses[:looks+1]),
                marker_time_s=times, sensor_time_s=np.arange(end),
                survey_nm=np.full((31, 31), np.nan), marker_nm=np.full(len(times), np.nan),
                sensor_K=np.full((end, 4), np.nan))


def _validate(data):
    records._keys(data, records.FIELDS)
    require(records._scalar("profile", data["profile"]) == PROFILE,
            "Expected a 14B packet. For 12B use reader.py, and for 13B use study13.py")
    plan = _clock(records._scalar("program", data["program"]),
                  records._scalar("announcement_s", data["announcement_s"]))
    pitch = records._scalar("pitch_nm", data["pitch_nm"])
    require(type(pitch) in (int, float) and abs(pitch-protocol.PITCH_NM) <= 1.e-8,
            "Expected a 22.4 nm marker pitch")
    releases = np.asarray(data["release_s"])
    require(releases.shape in ((2,), (3,)), "Supply warm and one or two in-scan releases")
    records._numeric("release_s", releases, releases.shape)
    n = len(releases)
    expected = plan.releases[:n]
    require(np.array_equal(releases, expected), f"Expected releases at {expected} s for this schedule")
    survey = records._numeric("survey_nm", data["survey_nm"], (31, 31))
    address = np.concatenate(plan.addresses[:n])
    actual = records._numeric("marker_address", data["marker_address"], address.shape, integer=True)
    require(np.array_equal(actual, address), "Wrong marker sample order for cap2")
    times = np.concatenate([v.pixels for v in plan.visits[:n]])
    t = records._numeric("marker_time_s", data["marker_time_s"], times.shape)
    require(np.max(np.abs(t-times)) <= protocol.CLOCK_TOLERANCE_S,
            "Timestamps differ from cap2 by over 0.5 microsecond. Check the distributed waits")
    marker = records._numeric("marker_nm", data["marker_nm"], times.shape)
    end = expected[-1]
    ticks = records._numeric("sensor_time_s", data["sensor_time_s"], (end,))
    require(np.array_equal(ticks, np.arange(end)), f"Expected sensor samples at seconds 0 to {end-1}")
    sensor = records._numeric("sensor_K", data["sensor_K"], (end, 4))
    cuts = np.cumsum([len(x) for x in plan.addresses[:n]])[:-1]
    samples = tuple(np.array(y, dtype=float, copy=True) for y in np.split(marker, cuts))
    return records.Packet(plan, np.array(survey, dtype=float, copy=True), samples,
                          np.array(sensor, dtype=float, copy=True, order="C"))


def load(path):
    """Read one NPZ or filled CSV directory. No pickle, extra fields or hidden labels."""
    try:
        p = Path(path)
        data = records._csv(p) if p.is_dir() else records._npz(p)
        _validate(data)
        return data
    except Refusal:
        raise
    except (OSError, ValueError, TypeError, EOFError, OverflowError, csv.Error,
            RuntimeError, zipfile.BadZipFile) as error:
        raise Refusal(f"Cannot read 14B measurements. {error}") from error


def prefix(data, looks):
    """Detach the requested complete prefix from an already recorded packet."""
    packet = _validate(data)
    require(type(looks) is int and 1 <= looks <= packet.looks, "Unreleased or unknown look")
    end = packet.plan.releases[looks]
    count = sum(len(x) for x in packet.markers[:looks+1])
    lengths = {"marker_address": count, "marker_time_s": count, "marker_nm": count,
               "sensor_time_s": end, "sensor_K": end, "release_s": looks+1}
    return {name: np.asarray(value)[:lengths[name]].copy() if name in lengths
            else np.asarray(value).copy() for name, value in data.items()}


class _Ledger(engine._Ledger):
    """The new prefix guard accounts for the additional elapsed marker time."""

    def __init__(self, plan, survey):
        super().__init__(plan, survey)
        self.noise = []

    def add(self, raw):
        from .frozen import reorder12
        from .frozen14 import fusion13, prefix_guard
        j = len(self.centers)
        v = self.plan.visits[j]
        ids = self.plan.addresses[j]
        xyz, rate = reorder12.read(v, raw, self.survey_fit, ids)
        require(xyz is not None and np.isfinite(xyz).all(), f"Profile fit failed at visit {j}")
        require(rate is not None and math.isfinite(rate.value), f"Unresolved rate at visit {j}")
        self.noise.append(fusion13.read(v, raw, ids, self.survey_fit+xyz))
        self.centers.append(v.center)
        self.xyz.append(xyz)
        self.rates.append(rate)
        prefix_guard.require_prefix(self.plan.visits, self.plan.visits[:j+1],
                                    [max(96, v.release)], self.centers,
                                    list(range(j+1)), self.rates)

    def score(self, sensors):
        from .frozen14 import fusion13
        j = len(self.centers)-1
        tick = self.plan.releases[j]
        require(j >= 1 and sensors.shape == (tick, 4), "Wrong thermometer prefix")
        local = engine._thermal(sensors, self.plan)
        diagnostics = {}
        scores = fusion13.scores(local, self.centers, self.xyz, np.array([tick], int),
                                 list(range(j+1)), self.rates, self.noise,
                                 visit_samples=self.counts, report=diagnostics)
        return float(scores[RULE.score]), diagnostics


def _run(data, readings):
    packet = _validate(data)
    from .frozen14.prefix_guard import sensor_prefix
    plan = packet.plan
    public = _public(plan)
    ledger = _Ledger(plan, packet.survey)
    ledger.add(packet.markers[0])
    for j in range(1, packet.looks+1):
        ledger.add(packet.markers[j])
        y = sensor_prefix(packet.sensors, plan.releases[j])
        score, details = ledger.score(y)
        view = public["visits"][j].copy()
        view.update(evidence=score, margin=score-RULE.threshold,
                    crossed=engine._above(score, RULE.threshold),
                    signed_rate_nm_per_s=float(ledger.rates[-1].value),
                    marker_xyz_relative_to_survey_nm=ledger.xyz[-1].tolist(),
                    detector_diagnostics=details)
        readings.append(view)

    first = next((v["issue_s"] for v in readings if v["crossed"]), None)
    if first is not None:
        status = "CHECK_REFERENCE"
        recommendation = "Check the marker against an independent reference before trusting the scan."
    elif packet.looks == 1:
        status = "NO_CROSSING_YET"
        recommendation = "Review the second reading at release 241 s. The first did not certify stability."
    else:
        status = "NO_CROSSING"
        recommendation = "Neither score crossed. If missed motion matters, check the marker independently."
    return dict(profile=PROFILE, policy=RULE.name, calibration=protocol.CALIBRATION,
                program=plan.program, announcement_s=plan.announcement_s, status=status,
                trace_per_line_s=public["trace_per_line_s"],
                in_scan_marker_travel_um=public["in_scan_marker_travel_um"],
                last_specimen_sample_s=public["last_specimen_sample_s"],
                evidence_kind=SCORE_KIND, comparison=">", threshold=RULE.threshold,
                first_alert_s=first, looks=readings, recommendation=recommendation,
                timing="Issue times include a modeled 0.10 s of analysis. No hardware action is performed.")


def advise(data):
    """Give a check recommendation or an explicit refusal for an observed prefix."""
    readings = []
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            report = _run(data, readings)
    except Refusal as error:
        report = engine.refusal(error, readings)
    except (ValueError, KeyError, TypeError, OverflowError, FloatingPointError,
            IndexError, AssertionError, np.linalg.LinAlgError) as error:
        report = engine.refusal(f"Input or fit invalid ({type(error).__name__}). "
                                "Check visibility, units and acquisition timing.", readings)
    report.update(profile=PROFILE, applicability=LIMIT, restart_risk=RESTART)
    return report
