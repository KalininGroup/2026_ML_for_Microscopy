"""Check the larger paired study without model or network access."""

import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import validate_hybrid as v
from experiments import validation_baselines as baseline
from experiments import validation_report as report


def table(folder, name):
    with (folder / (name + ".csv")).open() as file:
        return list(csv.DictReader(file))


def test_separate_scans_and_complete_responses():
    rows = v.records() + v.records(True)
    seeds = {r["seed"] for r in rows}
    assert len(seeds) == len(rows) == 168
    assert seeds.isdisjoint(v.old.SEEDS) and seeds.isdisjoint(v.old.HOLDOUT)
    assert [Counter(r["dataset"] for r in rows)[k] for k in report.DATA] == [
        48,
        24,
        24,
        24,
        48,
    ]
    assert len({r["input_sha256"] for r in rows}) == 168
    assert len({r["target_sha256"] for r in rows}) == 5
    actual = set(v.OUT.glob("replies/*.json")) | set(
        (v.OUT / "raeder").glob("replies/*.json")
    )
    expected = {v.response_path(r) for r in rows if r["needs_review"]}
    assert actual == expected and len(actual) == 100
    assert sum(r["n"] for r in rows) == 8380


@pytest.mark.parametrize("external", [False, True])
def test_saved_selection_and_scoring(external):
    folder, _ = v.layout(external)
    readings = defaultdict(list)
    for r in table(folder, "readings"):
        readings[int(r["seed"])].append(r)
    scans = table(folder, "scans")
    assert len(readings) == len(scans)
    for locked, s in zip(v.records(external), scans, strict=True):
        seed = locked["seed"]
        flags = v.load_response(locked)
        rr = readings[seed]
        assert s["dataset"] == locked["dataset"] and int(s["seed"]) == seed
        assert len(rr) == locked["n"] == int(s["calls"])
        assert (
            bool(int(s["queried"]))
            == locked["needs_review"]
            == any(int(r["candidate"]) for r in rr)
        )
        if not locked["needs_review"]:
            assert s["rules_error"] == s["hybrid_error"]
        for i, r in enumerate(rr, 1):
            assert int(r["reading"]) == i
            assert r["review_flag"] == (
                str(int(i in flags)) if locked["needs_review"] else ""
            )
            assert int(r["eligible"]) == (r["role"] != "reference")
            assert int(r["candidate"]) == (r["rules_label"] == "novelty")
            assert int(r["initiator"]) == (
                r["rules_label"] == "novelty" and r["role"] != "neighbour"
            )
            withheld = i in flags and r["rules_label"] == "novelty"
            assert int(r["withheld"]) == withheld
            assert int(r["rules_used"]) - int(r["hybrid_used"]) == withheld
            assert int(r["rules_used"]) <= int(r["eligible"])
        for kind in ["clean", "injected"]:
            part = [
                r
                for r in rr
                if int(r["eligible"])
                and (r["injection"] == "none") == (kind == "clean")
            ]
            assert len(part) == int(s[kind])
            for who in ["rules", "hybrid"]:
                assert int(s[who + "_" + kind]) == sum(
                    1 - int(r[who + "_used"]) for r in part
                )
            assert int(s["candidate_flag_" + kind]) == sum(
                int(r["withheld"]) for r in part
            )
        assert int(s["injected"]) + int(s["clean"]) + int(s["references"]) == len(rr)


@pytest.mark.parametrize("external", [False, True])
def test_equal_workload_comparisons(external):
    folder, _ = v.layout(external)
    candidates = table(folder, "candidates")
    for s, b in zip(table(folder, "summary"), table(folder, "baselines"), strict=True):
        assert s["dataset"] == b["dataset"]
        assert s["random_expected"] == b["random_expected"]
        assert s["candidate_flag_injected"] == b["reviewer_hits"]
        assert int(s["flags"]) == int(s["candidate_flag_injected"]) + int(
            s["candidate_flag_clean"]
        )
        rows = [r for r in candidates if r["dataset"] == s["dataset"]]
        assert int(b["candidates"]) == len(rows)
        if s["dataset"] not in [v.ext.NAME, v.SETS[0]]:
            assert not any(r["largest_drop"] for r in rows)
            continue
        assert int(s["flags"]) == sum(int(r["by_recording"]) for r in rows)
        for seed in {r["seed"] for r in rows}:
            group = [r for r in rows if r["seed"] == seed]
            n = sum(int(r["reviewed"]) for r in group)
            assert n == sum(int(r["by_scan"]) for r in group)
            expected = sorted(
                group, key=lambda r: (-int(r["largest_drop"]), int(r["reading"]))
            )[:n]
            assert all(int(r["by_scan"]) for r in expected)


def test_bootstrap_without_eligible_draws():
    ix = np.array([[0, 0], [0, 1], [1, 1]])
    assert report.uncertainty([0, 0], [0, 0], ix) == (None, None, None, 0)
    assert report.uncertainty([0, 1], [0, 2], ix) == (0.5, 0.5, 0.5, 2)
    assert report.uncertainty([1, 0], [1, 3], ix)[0] == 0.25


def test_random_expectation_and_convolution():
    assert baseline.hit_distribution(5, 2, 2) == pytest.approx([0.3, 0.6, 0.1])
    batch = [{"injected": 1, "reviewed": 1}, {"injected": 0, "reviewed": 0}]
    assert baseline.random_comparison([batch, batch], 2) == pytest.approx((1, 0.25))


@pytest.mark.parametrize("name", v.SETS)
def test_one_locked_stream_on_each_recording(name):
    pytest.importorskip("mexpsimu")
    row = next(r for r in v.records() if r["dataset"] == name)
    result, prompt = v.prepare((name, row["seed"]))
    v.verify_record(row, result)
    assert "novelty" not in prompt and "injected" not in prompt
    assert len(prompt.splitlines()[-1].split()) in {132, 196, 260}


def test_wrong_archive_fails_closed():
    with pytest.raises(ValueError, match="Wrong data archive"):
        v.ext.read_sheet(b"other data")


@pytest.mark.skipif(not os.getenv("RAEDER_ZIP"), reason="requires public Ræder archive")
def test_external_recording_and_stopping_scan():
    curves, voltage = v.ext.data()
    assert curves.shape == (40, 40, 128) and np.isfinite(curves).all()
    assert np.all(np.diff(voltage) > 0)
    assert 0 < voltage[0] < 0.003 and 14.99 < voltage[-1] < 15
    row = next(r for r in v.records(True) if r["n"] < 50)
    record, prompt = v.prepare((row["dataset"], row["seed"]))
    v.verify_record(row, record)
    assert "14.999 V" in prompt and row["n"] == 30
