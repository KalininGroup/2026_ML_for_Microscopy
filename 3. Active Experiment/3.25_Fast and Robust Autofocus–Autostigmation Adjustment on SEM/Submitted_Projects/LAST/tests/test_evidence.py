import json
from copy import deepcopy

import pytest

from last import evidence
from last.cli import main
from last.evidence import (
    BASELINE,
    TRACE_FIXTURE,
    compare_traces,
    from_trace,
    json_lines,
    read_records,
    verify,
)
from last.reporting import check_summary, summarize


def trace(*extensions, start=(-1, 0, 0), outcome="success", distance=0):
    events = [
        dict(kind="reset", acquired=(0, 0, 0), charged=1, frame="initial"),
        *extensions,
    ]
    final = events[-1]
    return dict(
        volume="vol_20",
        cap=2,
        arm="L+E+F",
        start=start,
        outcome=outcome,
        success=outcome == "success",
        charges=final["charged"],
        last_acquired=final["acquired"],
        distance=distance,
        events=events,
    )


def test_paid_return_and_explicit_stop_at_cap():
    row = trace(
        dict(kind="return_requested", request=(1, 0, 0), acquired=(0, 0, 0), charged=1),
        dict(
            kind="acquire",
            request=(1, 0, 0),
            acquired=(1, 0, 0),
            charged=2,
            frame="return",
        ),
        dict(kind="stop", request=(1, 0, 0), acquired=(1, 0, 0), charged=2),
    )
    summary = from_trace(row, 2, 4)
    assert summary.first_visit == 2
    assert summary.charges == 2
    wrong = deepcopy(row)
    wrong["events"][-1] = dict(kind="truncated", acquired=(1, 0, 0), charged=2)
    wrong.update(outcome="truncated", success=False)
    assert from_trace(wrong, 2, 4).first_visit == 2
    wrong["success"] = True
    with pytest.raises(ValueError, match="exact-stop"):
        from_trace(wrong, 2, 4)


def test_reserve_stay_requires_no_extra_charge():
    row = trace(
        dict(kind="stop", request=(0, 0, 0), acquired=(0, 0, 0), charged=1),
        start=(0, 0, 0),
    )
    assert from_trace(row, 2, 4).first_visit == 1
    assert from_trace(row, 2, 4).charges == 1


def test_boundary_exit_charges_without_replacing_last_frame():
    row = trace(
        dict(kind="left_area", request=(2, 0, 0), acquired=(0, 0, 0), charged=2),
        start=(1, 0, 0),
        outcome="left_area",
        distance=3,
    )
    assert from_trace(row, 1, 1).first_visit is None
    assert from_trace(row, 1, 1).acquired == (0, 0, 0)
    with pytest.raises(ValueError, match="exit inside margin"):
        from_trace(row, 2, 1)


def test_corrupted_fingerprint_is_rejected_with_first_event(tmp_path):
    row = next(r for r in json_lines(TRACE_FIXTURE) if r["arm"] == "L")
    row["events"][0]["frame"] = "intentionally corrupted"
    f = tmp_path / "wrong.jsonl"
    f.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Behavior mismatch .*event 0"):
        compare_traces(f, ["vol_20"], ("L",), 729)


def test_missing_and_duplicate_reference_fail(tmp_path):
    assert main(["verify", "--evidence", str(tmp_path / "absent.gz")]) == 1
    f = tmp_path / "duplicate.jsonl"
    row = next(iter(read_records().values()))
    f.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate episode"):
        read_records(f)


def test_packaged_references_are_fingerprinted(monkeypatch):
    monkeypatch.setattr(evidence, "EPISODES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch for episodes"):
        read_records()
    monkeypatch.undo()
    monkeypatch.setattr(evidence, "TRACES_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch for vol_20-traces"):
        verify()


def test_truncated_evidence_is_reported_without_traceback(tmp_path, capsys):
    data = BASELINE.read_bytes()
    truncated = tmp_path / "truncated.jsonl.gz"
    truncated.write_bytes(data[: len(data) // 2])
    assert main(["verify", "--evidence", str(truncated)]) == 1
    assert capsys.readouterr().err.startswith("LAST: ")


def test_complete_reference_and_known_paired_corrections():
    assert verify() == (77184, 13122)
    result = summarize()
    check_summary(result)
    assert result["caps"]["25"]["history"]["ever"] == 1441
    assert result["caps"]["25"]["verified"]["ever"] == 1375
    assert result["caps"]["50"]["verified"]["ever"] == 1671
    assert result["caps"]["25"]["L+E+F"]["exact_volume_percent"] == 55.61
    assert result["caps"]["25"]["L+E+F"]["exact_pooled_percent"] == 56.37
    assert result["paired"]["25:L+E+F:L+E"]["gains"] == 699
    assert result["paired"]["25:L+E+F:L+E"]["losses"] == 0
    assert result["paired"]["50:L+E+F:L+E"]["gains"] == 1067
