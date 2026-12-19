"""Integrity checks for the Phase 3A.1 physical-audit deliverables."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a1"
INSTRUMENT_CASES = {
    "case-011", "case-017", "case-020", "case-021", "case-045",
    "case-048", "case-055", "case-067", "case-073", "case-079",
}
CONTROL_CASES = {
    "case-001", "case-003", "case-004", "case-009", "case-031", "case-051", "case-070",
}


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    selection = read_csv("case_selection.csv")
    measurements = read_csv("physical_audit_measurements.csv")
    summary = read_csv("physical_audit_summary.csv")
    proposals = read_csv("proposed_feature_dictionary.csv")
    manifest = json.loads((RESULTS / "audit_manifest.json").read_text(encoding="utf-8"))

    assert {row["case"] for row in selection if row["origin"] == "instrument"} == INSTRUMENT_CASES
    assert {row["case"] for row in selection if row["audit_role"] == "fixed comparison control"} == CONTROL_CASES
    assert {row["case"] for row in measurements} == INSTRUMENT_CASES | CONTROL_CASES
    assert {row["case"] for row in summary} == INSTRUMENT_CASES
    assert len(summary) == 10 and len(proposals) == 7
    assert sum(row["phase2_correct"] == "True" for row in summary) == 3
    assert sum(row["phase2_oof_prediction"] == "sample" for row in summary) == 5
    assert sum(row["phase2_oof_prediction"] == "beam" for row in summary) == 2
    assert [int(row["priority"]) for row in proposals] == list(range(1, 8))

    for case in INSTRUMENT_CASES | CONTROL_CASES:
        for suffix in ("png", "pdf"):
            assert (RESULTS / "figures" / "cases" / f"{case}_physical_diagnostics.{suffix}").is_file()
    for case in INSTRUMENT_CASES:
        for suffix in ("png", "pdf"):
            assert (RESULTS / "figures" / "cases" / f"{case}_detector_persistence.{suffix}").is_file()
    for suffix in ("png", "svg", "pdf"):
        assert (RESULTS / "figures" / "summary" / f"physical_signature_matrix.{suffix}").is_file()

    for key in (
        "test_labels_accessed",
        "classifier_trained",
        "model_features_modified",
        "final_predictions_generated",
    ):
        assert manifest[key] is False

    assert (RESULTS / "PHASE3A1_PHYSICAL_AUDIT_REPORT.md").is_file()
    assert (RESULTS / "README.md").is_file()
    print("Phase 3A.1 integrity checks passed: 10 instruments, 7 controls, 7 unimplemented proposals.")


if __name__ == "__main__":
    main()
