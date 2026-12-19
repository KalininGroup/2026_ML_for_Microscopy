"""Public acquisition clocks and immutable simulated alarm rules."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CALIBRATION = "simulated calibration only"
SOURCE_SHA = "85767732eaca2e7cc762744be3a46405051ae8a5d3e5e714750d9afc5da5851e"
PROGRAMS = ("cool", "hold", "ramp")
ANNOUNCEMENTS = (116, 144, 168, 196)
PITCH_NM = 22.4
SLOT_S = 4. / 961.
LATENCY_S = .10
CLOCK_TOLERANCE_S = 5.e-7


class Refusal(ValueError):
    """A malformed or unsupported measurement should never look like a quiet scan."""


def require(test, reason):
    if not test:
        raise Refusal(reason)


def checked(path, expected):
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise Refusal(f"Missing or unreadable model file {path.name}") from error
    require(hashlib.sha256(payload).hexdigest() == expected, f"Checksum mismatch for {path.name}")
    return payload


@lru_cache(maxsize=1)
def provenance():
    meta = json.loads(checked(ROOT / "sources.json", SOURCE_SHA))
    for name, record in meta["numerical_sources"].items():
        checked(ROOT / "frozen" / name, record["packaged_sha256"])
    return meta


@dataclass(frozen=True)
class Rule:
    profile: str
    arm: str
    score: str
    threshold: float
    rows: tuple[int, int]
    route: str = "triangle"
    special_144: int | None = None

    def seams(self, announcement_s):
        if self.special_144 is not None and announcement_s == 144:
            return self.special_144, self.rows[1]
        return self.rows

    @property
    def name(self):
        return self.arm + "/" + self.score


RULES = {"12B": Rule("12B", "two_tri", "bayes", .5116473979831673, (61, 119))}


@dataclass(frozen=True)
class Clock:
    rule: Rule
    program: str
    announcement_s: int
    path: object
    visits: tuple
    addresses: tuple
    releases: tuple[int, ...]

    def summary(self):
        grid = self.path.timing()
        line_start = self.path.row_clock()
        final = float(grid[-1, -1])
        visits = []
        for i, v in enumerate(self.visits):
            entry = {
                "visit": i, "sample_count": int(v.samples),
                "first_sample_s": float(v.pixels[0]), "last_sample_s": float(v.pixels[-1]),
                "release_s": int(v.release),
            }
            if i:
                issue = v.release + LATENCY_S
                row = int(np.searchsorted(line_start, issue+2.))
                entry.update(
                    after_rows=int(self.path.seams[i-1]), issue_s=float(issue),
                    last_sensor_s=int(v.release-1),
                    specimen_addresses_remaining=int((grid >= issue).sum()),
                    next_row_after_2s=row if row < len(grid) else None,
                    seconds_from_next_row_to_last_sample=(
                        float(final-line_start[row]) if row < len(grid) else None),
                )
            visits.append(entry)
        return dict(profile=self.rule.profile, policy=self.rule.name,
                    program=self.program, announcement_s=self.announcement_s,
                    calibration=CALIBRATION, pitch_nm=PITCH_NM, marker_slot_s=SLOT_S,
                    last_specimen_sample_s=final, visits=visits)


def clock(profile, program, announcement_s):
    """Resolve a public clock before considering any measurements."""
    require(isinstance(profile, str) and profile in RULES,
            f"Unsupported profile. Choose from {', '.join(RULES)}")
    require(isinstance(program, str) and program in PROGRAMS,
            "Unknown heating program. Supported values are cool, hold and ramp")
    require(type(announcement_s) is int and announcement_s in ANNOUNCEMENTS,
            "Expected an announced heater switch of 116, 144, 168 or 196 seconds")
    meta = provenance()
    rule = RULES[profile]
    if profile == "12B":
        require(rule.threshold == meta["threshold"], "The frozen threshold does not match its source")
    from .frozen import design12, schedule
    path = schedule.Path(80, rule.seams(announcement_s), 272)
    visits = path.visits()
    ids = tuple(design12.route(v, j, rule.route).copy() for j, v in enumerate(visits))
    require(tuple(len(a) for a in ids) == (961, 496, 465)
            and np.array_equal(np.sort(np.concatenate(ids[1:])), np.arange(961)),
            "Inconsistent two-visit schedule")
    return Clock(rule, program, announcement_s, path, visits, ids, tuple(v.release for v in visits))


def packet_grid(profile, program, announcement_s, looks=2):
    """Return exact routing and timestamps, with empty measurement slots."""
    plan = clock(profile, program, announcement_s)
    require(type(looks) is int and looks in (1, 2), "Choose one or two released looks")
    addresses = np.concatenate(plan.addresses[:looks+1])
    times = np.concatenate([v.pixels for v in plan.visits[:looks+1]])
    end = plan.releases[looks]
    return dict(profile=profile, program=program, announcement_s=announcement_s,
                pitch_nm=PITCH_NM, release_s=np.asarray(plan.releases[:looks+1]),
                marker_address=addresses, marker_time_s=times,
                sensor_time_s=np.arange(end), survey_nm=np.full((31, 31), np.nan),
                marker_nm=np.full(len(times), np.nan), sensor_K=np.full((end, 4), np.nan))
