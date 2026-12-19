import json
from pathlib import Path

from mic3.audit.hypothesis import Registry


def test_archived_sweeps_match_registrations():
    reg = Registry()
    provenance = Path("provenance/provenance.jsonl").read_text()
    # Verify the archived bytes without recomputing large FFTs in a provenance test.
    sweeps = sorted((reg.root / "sweeps").glob("H-*/*-temview.json"))
    assert sweeps
    for path in sweeps:
        h = reg.load(path.parent.name)
        assert h.compute_hash() == h.content_hash
        assert f"[{h.id}]" in provenance
        sweep = json.loads(path.read_text())
        assert sweep["hypothesis_hash"] == h.content_hash
        assert sweep["started_at"] >= h.registered_at
        for point in sweep["points"]:
            assert point["predicted"] == h.predictions[point["index"]]


def test_patch_evidence_covers_every_report():
    import hashlib

    report = json.loads(Path("results/patch_validation.json").read_text())
    findings = {p.parent.name for p in Path("findings").glob("*/REPORT.md")}
    assert set(report["checks"]) == findings
    for name, result in report["checks"].items():
        patch = Path("patches", name + ".patch")
        assert hashlib.sha256(patch.read_bytes()).hexdigest() == result["patch_sha256"]
        assert (result["before"], result["after"]) == ("FAIL", "PASS")
    for suffix, record in report["preserved"].items():
        archive = next(Path("results/audit/sweeps").glob(f"H-*{suffix}/*-temview.json"))
        points = json.loads(archive.read_text())["points"]
        assert len(set(record["indices"])) == record["passed"]
        assert all(points[i]["passed"] for i in record["indices"])


def test_trace_reproduces_registered_extremes_and_control():
    trace = json.loads(Path("results/mcp_replay.json").read_text())
    h = Registry().load(trace["registered_design"])
    assert trace["archive_sha256"] == h.compute_hash()
    assert trace["unregistered_sweep"] == "GATE_REFUSED"
    assert [p["passed"] for p in trace["sweep"]["points"]] == [False, False, True]
    for point in trace["sweep"]["points"]:
        assert point["predicted"] == h.predictions[point["index"]]


def test_each_patch_also_passed_alone():
    report = json.loads(Path("results/patch_validation.json").read_text())
    assert set(report["isolated"]) == set(report["checks"])
    assert all(row["after"] == "PASS" for row in report["isolated"].values())
