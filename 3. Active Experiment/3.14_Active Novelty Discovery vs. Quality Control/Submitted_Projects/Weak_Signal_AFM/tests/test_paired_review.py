"""The saved comparison must replay without sending anything to a model."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import paired_review as study
from experiments import score_review as scoring


@pytest.mark.parametrize(
    "bad",
    [
        "[1,2]",
        '{"discard":[0]}',
        '{"discard":[51]}',
        '{"discard":[true]}',
        '{"discard":[2,2]}',
        '{"discard":["3"]}',
        '{"discard":[],"notes":"x"}',
    ],
)
def test_reject_malformed_exclusions(bad):
    with pytest.raises(ValueError):
        study.parse(bad, 50)


def test_only_correct_response_can_be_credited():
    row = {"input_sha256": "abcd", "n": 2}
    reply = {"input_sha256": "abcd", "model": study.MODEL, "reply": '{"discard":[1,2]}'}
    assert study.check_reply(row, reply) == {1, 2}
    for wrong in [{"model": "different"}, {"input_sha256": "elsewhere"}]:
        with pytest.raises(ValueError):
            study.check_reply(row, {**reply, **wrong})


def test_whole_scan_swaps_and_pooled_denominators():
    base = {
        "clean": 7,
        "rules_lost": 0,
        "claude_lost": 0,
        "claude_error": 0.6,
        "rules_error": 0.5,
    }
    result = scoring.paired(
        [
            {**base, "artifacts": n, "rules_caught": 0, "claude_caught": 1}
            for n in [1, 3, 6]
        ]
    )
    assert result["caught"][2] == pytest.approx(0.3)
    assert result["p"] == 0.25
    assert result["lost"] == [0.0] * 5
    assert result["error"][2] == pytest.approx(0.1)


def test_frozen_payload_has_only_numeric_measurements():
    pytest.importorskip("mexpsimu")
    frozen = next(study.verified())
    row, run, _, prompt = frozen
    lines = prompt.removeprefix(study.TASK).strip().splitlines()
    assert len(lines) == row["n"]
    for i, line in enumerate(lines):
        parts = line.split()
        assert len(parts) == 132 and int(parts[0]) == i + 1
        assert [int(parts[1]), int(parts[2])] == list(run.measured[i])
        assert float(parts[3]) > 0
        assert max(abs(int(s)) for s in parts[4:]) == 1000
        assert np.isfinite(study.decode(line)).all()


def test_audit_matches_response_ids_and_reference_policy():
    with (study.OUT / "readings.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (study.OUT / "scans.csv").open() as f:
        counts = list(csv.DictReader(f))
    assert [int(g["seed"]) for g in counts] == list(study.SEEDS)
    assert len(rows) == sum(int(g["calls"]) for g in counts) == 600
    for g in counts:
        seed = g["seed"]
        records = [r for r in rows if r["seed"] == seed]
        assert [int(r["reading"]) for r in records] == list(
            range(1, int(g["calls"]) + 1)
        )
        saved = json.loads((study.OUT / f"response-{seed}.json").read_text())
        assert {
            int(r["reading"]) for r in records if int(r["claude_flag"])
        } == study.parse(saved["reply"], len(records))
        for r in records:
            assert (r["role"] == "reference") == (r["eligible"] == "0")
            if r["role"] == "reference":
                assert r["claude_excluded"] == r["rules_excluded"] == ""
            else:
                assert r["claude_flag"] == r["claude_excluded"]
        for who in ("rules", "claude"):
            for outcome, corrupted in [("caught", True), ("lost", False)]:
                assert int(g[who + "_" + outcome]) == sum(
                    int(r[who + "_excluded"])
                    for r in records
                    if r["eligible"] == "1" and (r["injection"] != "none") == corrupted
                )


def test_full_replay_without_model(tmp_path):
    pytest.importorskip("mexpsimu")
    scans, rows = scoring.evaluate()
    for name, table in [("scans", scans), ("readings", rows)]:
        path = tmp_path / (name + ".csv")
        scoring.write_csv(path, table)
        assert path.read_text() == (study.OUT / path.name).read_text()


def test_selective_filter_only_overrides_retained_novelty():
    labels = [
        "novelty",
        "normal",
        "one pixel",
        "unconfirmed",
        "artifact",
        "reference",
        "novelty",
    ]
    original = np.array([True, True, True, True, False, False, True])
    expected = [False, True, True, True, False, False, True]
    keep = scoring.selective_keep(original, labels, {1, 2, 3, 4, 5, 6})
    assert keep.tolist() == expected
    assert original[0] and not np.any(keep & ~original)


def test_holdout_is_separate_and_uses_identical_policy():
    assert set(study.SEEDS).isdisjoint(study.HOLDOUT)
    with (study.OUT / "holdout" / "readings.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 600 and {int(r["seed"]) for r in rows} == set(study.HOLDOUT)
    for r in rows:
        if r["role"] == "reference":
            assert r["selective_excluded"] == ""
        else:
            assert bool(int(r["selective_excluded"])) == (
                r["rules_excluded"] == "1"
                or (r["rules_label"] == "novelty" and r["claude_flag"] == "1")
            )


def test_replay_holdout_without_model(tmp_path):
    pytest.importorskip("mexpsimu")
    scans, rows = scoring.evaluate(True)
    for name, table in [("scans", scans), ("readings", rows)]:
        path = tmp_path / (name + ".csv")
        scoring.write_csv(path, table)
        assert path.read_text() == (study.OUT / "holdout" / path.name).read_text()
    groups = scoring.candidates(rows)
    for category in ("clean", "injected"):
        assert (
            groups["all_candidates_" + category]["flagged"]
            == groups["all_candidates_" + category]["selective"]
        )
        assert (
            groups["all_candidates_" + category]["flagged"]
            >= groups["initiators_" + category]["flagged"]
        )


def test_holdout_figure_matches_reviewed_stream():
    pytest.importorskip("mexpsimu")
    from experiments import review_figure

    assert review_figure.chart() == (study.OUT / "holdout" / "flagged.svg").read_text()
