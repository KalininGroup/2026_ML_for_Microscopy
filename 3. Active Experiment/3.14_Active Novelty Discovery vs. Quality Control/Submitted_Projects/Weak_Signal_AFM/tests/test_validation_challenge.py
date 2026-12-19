"""The leakage comparison must stay separate from population estimates."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import challenge_report as report
from experiments import validation_challenge as study


def table(name):
    with (study.OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_screening_and_no_overlap():
    frozen = json.loads((study.OUT / "inputs.json").read_text())
    rows = frozen["records"]
    assert len({r["seed"] for r in rows}) == len(rows) == 560
    old = study.v.records() + study.v.records(True)
    assert not {r["seed"] for r in rows}.intersection(r["seed"] for r in old)
    chosen = study.records()
    for name in study.NAMES:
        matches = [r for r in rows if r["dataset"] == name and r["leaks"] > 0]
        assert len(matches) >= 12
        assert [
            r for r in chosen if r["dataset"] == name and r["arm"] == "leak"
        ] == matches[:12]
        controls = [r for r in rows if r["dataset"] == name and r["arm"] == "control"]
        assert len(controls) == 24 and all(
            r["leaks"] == 0 and r in chosen for r in controls
        )
    assert {study.v.response_path(r) for r in chosen if r["needs_review"]} == set(
        (study.OUT / "replies").glob("*.json")
    )


def test_scan_counts_and_balanced_selection():
    candidates = defaultdict(list)
    for r in table("candidates"):
        candidates[int(r["seed"])].append(r)
    scans = table("scans")
    for row, scan in zip(study.records(), scans, strict=True):
        assert row["seed"] == int(scan["seed"])
        rr = candidates[row["seed"]]
        assert len(rr) == int(scan["candidates"])
        flagged = study.v.load_response(row)
        assert all(int(r["reviewer"]) == (int(r["reading"]) in flagged) for r in rr)
        assert sum(r["injection"] == "leak" for r in rr) == row["leaks"]
        if row["arm"] == "control":
            assert all(r["injection"] == "none" for r in rr)
        for method in report.METHODS:
            picked = [r for r in rr if int(r[method])]
            assert len(picked) == int(scan["flags"])
            assert sum(r["injection"] == "leak" for r in picked) == int(
                scan[method + "_leak"]
            )
            if method != "reviewer":
                expected = sorted(
                    rr, key=lambda r: (-float(r[method + "_score"]), int(r["reading"]))
                )
                assert all(int(r[method]) for r in expected[: len(picked)])
    for s in table("summary"):
        batch = [
            r for r in scans if r["dataset"] == s["dataset"] and r["arm"] == s["arm"]
        ]
        assert int(s["scans"]) == len(batch)
        count = "flags" if s["arm"] == "control" else "reviewer_leak"
        assert int(s["successes"]) == sum(int(r[count]) > 0 for r in batch)


def test_wilson_intervals():
    assert report.wilson(0, 0) == (None, None)
    assert report.wilson(0, 24) == pytest.approx((0, 0.137976), abs=1e-6)
    assert report.wilson(12, 12) == pytest.approx((0.757506, 1), abs=1e-6)
