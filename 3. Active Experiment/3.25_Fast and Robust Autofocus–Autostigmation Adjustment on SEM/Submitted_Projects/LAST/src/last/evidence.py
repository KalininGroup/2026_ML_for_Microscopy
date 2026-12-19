"""Stable episode records and independent verification of saved or replayed data."""

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

from .protocol import (
    ASSETS,
    CLASSICAL_ARMS,
    EPISODES_SHA256,
    LEARNED_ARMS,
    TRACES_SHA256,
    ZERO,
    Position,
    add,
    load_protocol,
    verify_file,
)

Key = tuple[str, int, Position, str]
BASELINE = ASSETS / "episodes.jsonl.gz"
TRACE_FIXTURE = ASSETS / "vol_20-traces.jsonl.gz"
TERMINALS = {
    "success": "stop",
    "wrong_stop": "stop",
    "truncated": "truncated",
    "left_area": "left_area",
}
CHARGED = {"reset", "acquire", "left_area"}
FRAME_EVENTS = {"reset", "acquire"}
EVENTS = CHARGED | {
    "stop",
    "truncated",
    "reset_read",
    "saved_score",
    "saved_center",
    "return_requested",
    "reserve",
    "verify_return",
}


class Record(NamedTuple):
    volume: str
    cap: int
    start: Position
    arm: str
    outcome: str
    charges: int
    first_visit: int | None
    acquired: Position
    terminal: str
    digest: str

    @property
    def key(self) -> Key:
        return self.volume, self.cap, self.start, self.arm


def json_lines(path: Path) -> Iterator:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def canonical(row: dict) -> bytes:
    stable = {name: value for name, value in row.items() if name != "elapsed"}
    return json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def from_trace(row: dict, margin: int, half: int) -> Record:
    start = tuple(row["start"])
    key = row["volume"], row["cap"], start, row["arm"]
    events = row["events"]
    expect(
        bool(events) and events[0]["kind"] == "reset",
        f"{key}: missing initial acquisition",
    )
    cap = row["cap"]
    first_visit = None
    last = ZERO
    charge = 0
    for index, event in enumerate(events):
        kind = event["kind"]
        label = f"{key} event {index} ({kind})"
        expect(
            kind in EVENTS and (kind != "reset" or index == 0),
            f"{label}: unknown or repeated event",
        )
        expect(
            kind not in ("stop", "truncated", "left_area") or index == len(events) - 1,
            f"{label}: event follows terminal",
        )
        charge += kind in CHARGED
        expect(event["charged"] == charge <= cap, f"{label}: charge mismatch")
        if kind in FRAME_EVENTS:
            last = tuple(event["acquired"])
            expect(bool(event.get("frame")), f"{label}: missing frame identifier")
            expect(
                max(map(abs, add(start, last))) <= half + margin,
                f"{label}: frame outside margin",
            )
            if kind == "acquire":
                expect(
                    tuple(event["request"]) == last,
                    f"{label}: request differed from acquisition",
                )
            if add(start, last) == ZERO and first_visit is None:
                first_visit = charge
        else:
            expect(
                tuple(event["acquired"]) == last and not event.get("frame"),
                f"{label}: unmeasured frame",
            )
        if kind == "left_area":
            expect(
                max(map(abs, add(start, event["request"]))) > half + margin,
                f"{label}: exit inside margin",
            )
        if kind == "truncated":
            expect(charge == cap, f"{label}: truncated before cap")
    terminal = events[-1]["kind"]
    outcome = row["outcome"]
    expect(
        TERMINALS.get(outcome) == terminal, f"{key}: outcome and final event disagree"
    )
    success = terminal == "stop" and add(start, last) == ZERO
    expect(
        row["success"] == success == (outcome == "success"),
        f"{key}: incorrect exact-stop label",
    )
    expect(
        tuple(row["last_acquired"]) == last and row["charges"] == charge,
        f"{key}: wrong final state",
    )
    expect(
        row.get("target_ever_acquired", first_visit is not None)
        == (first_visit is not None),
        f"{key}: incorrect visit flag",
    )
    requested = events[-1]["request"] if terminal == "left_area" else last
    expect(
        row["distance"] == sum(map(abs, add(start, requested))),
        f"{key}: incorrect final distance",
    )
    return Record(
        *key,
        outcome,
        charge,
        first_visit,
        last,
        terminal,
        hashlib.sha256(canonical(row)).hexdigest(),
    )


def read_records(path: Path = BASELINE) -> dict[Key, Record]:
    if path.resolve() == BASELINE.resolve():
        verify_file(path, EPISODES_SHA256)
    rows = {}
    for data in json_lines(path):
        (
            volume,
            cap,
            start,
            arm,
            outcome,
            charges,
            first_visit,
            last,
            terminal,
            digest,
        ) = data
        record = Record(
            volume,
            cap,
            tuple(start),
            arm,
            outcome,
            charges,
            first_visit,
            tuple(last),
            terminal,
            digest,
        )
        key = record.key
        expect(key not in rows, f"Duplicate episode: {key}")
        expect(
            TERMINALS.get(outcome) == terminal and 1 <= charges <= cap,
            f"{key}: invalid outcome or charge",
        )
        expect(
            first_visit is None or 1 <= first_visit <= charges,
            f"{key}: invalid first visit",
        )
        expect(
            (outcome == "success")
            == (terminal == "stop" and add(record.start, record.acquired) == ZERO),
            f"{key}: invalid exact stop",
        )
        expect(
            outcome != "success" or first_visit is not None,
            f"{key}: success without a visit",
        )
        expect(
            len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
            f"{key}: invalid digest",
        )
        rows[key] = record
    return rows


def expected_keys(
    plan: dict, volumes: list[str], arms: tuple[str, ...], stride: int = 1
) -> set[Key]:
    return {
        (volume, cap, tuple(start), arm)
        for volume in volumes
        for cap in plan["caps"]
        for start in plan["starts"][volume][::stride]
        for arm in arms
    }


def verify_keys(measured: set[Key], expected: set[Key]) -> None:
    missing = expected - measured
    extra = measured - expected
    expect(
        not missing and not extra,
        f"Episode coverage differs: {len(missing)} missing, {len(extra)} extra. "
        f"First examples: {min(missing, default=None)}, {min(extra, default=None)}",
    )


def plan_half(plan: dict, volume: str) -> int:
    return max(abs(value) for point in plan["starts"][volume] for value in point)


def first_difference(expected: dict, measured: dict) -> str:
    expected = json.loads(canonical(expected))
    measured = json.loads(canonical(measured))
    for index, (first, second) in enumerate(
        zip(expected["events"], measured["events"])
    ):
        if first != second:
            return f"event {index}: expected {first}, measured {second}"
    if len(expected["events"]) != len(measured["events"]):
        return f"event count: expected {len(expected['events'])}, measured {len(measured['events'])}"
    for key in sorted(expected.keys() | measured.keys()):
        if expected.get(key) != measured.get(key) or (key in expected) != (
            key in measured
        ):
            return f"field {key}: expected {expected.get(key)}, measured {measured.get(key)}"
    return "canonical row differs"


def compare_traces(
    path: Path,
    volumes: list[str],
    arms: tuple[str, ...],
    stride: int = 1,
    reference: dict[Key, Record] | None = None,
) -> int:
    plan = load_protocol()
    reference = read_records() if reference is None else reference
    expected = expected_keys(plan, volumes, arms, stride)
    seen = set()
    for row in json_lines(path):
        volume = row["volume"]
        expect(volume in volumes, f"Unexpected volume: {volume}")
        actual = from_trace(row, plan["margin"], plan_half(plan, volume))
        key = actual.key
        expect(key not in seen, f"Duplicate episode: {key}")
        expect(key in expected, f"Unexpected episode: {key}")
        if actual != reference[key]:
            detail = (
                f"expected digest {reference[key].digest}, measured {actual.digest}"
            )
            if volume == "vol_20":
                fixture = next(
                    (
                        r
                        for r in json_lines(TRACE_FIXTURE)
                        if (r["volume"], r["cap"], tuple(r["start"]), r["arm"]) == key
                    ),
                    None,
                )
                if fixture is not None:
                    detail = first_difference(fixture, row)
            raise ValueError(f"Behavior mismatch for {key}: {detail}")
        seen.add(key)
    verify_keys(seen, expected)
    return len(seen)


def verify(path: Path = BASELINE) -> tuple[int, int]:
    plan = load_protocol()
    verify_file(TRACE_FIXTURE, TRACES_SHA256)
    rows = read_records(path)
    expected = expected_keys(
        plan, plan["evaluation_volumes"], CLASSICAL_ARMS + LEARNED_ARMS
    )
    verify_keys(set(rows), expected)
    traces = compare_traces(
        TRACE_FIXTURE, ["vol_20"], CLASSICAL_ARMS + LEARNED_ARMS, reference=rows
    )
    return len(rows), traces
