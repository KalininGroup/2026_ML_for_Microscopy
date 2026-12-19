"""Final integrity checks for the frozen Phase 3A.3 deliverables."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a3"
FIGURES = (
    "registration_recovery_and_drift",
    "detector_coordinate_robustness",
    "temporal_shape_robustness",
    "quadrupole_azimuth_sensitivity",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    integrity = json.loads((RESULTS / "feature_exchange_integrity.json").read_text(encoding="utf-8"))
    schema = json.loads((RESULTS / "frozen_feature_schema.json").read_text(encoding="utf-8"))
    reproducibility = json.loads((RESULTS / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    validation = json.loads((RESULTS / "validation_manifest.json").read_text(encoding="utf-8"))
    single = json.loads((RESULTS / "single_case_interface_test.json").read_text(encoding="utf-8"))
    end_to_end = pd.read_csv(RESULTS / "end_to_end_registration_cases.csv")
    exchange = pd.read_csv(ROOT / "results" / "phase3a2" / "development_features_phase3a2.csv")

    assert integrity["checks_pass"] and single["passed"]
    assert schema["numeric_feature_count"] == 26
    assert len(schema["original_phase2_numeric_features"]) == 20
    assert len(schema["retained_phase3a_numeric_features"]) == 6
    assert len(exchange) == 30 and exchange.case.nunique() == 30
    assert not {"origin", "label", "prediction", "oof_prediction"}.intersection(exchange.columns)
    assert validation["end_to_end_sequence_count"] == 64
    assert set(validation["end_to_end_methods"]) == {"ideal", "stage_only", "estimated"}
    assert end_to_end.sequence_id.nunique() == 64 and len(end_to_end) == 192
    assert validation["phase2_registration_modified"] is False
    assert validation["phase3a2_features_modified"] is False
    assert validation["hidden_test_labels_accessed"] is False
    assert validation["classifier_trained"] is False
    assert reproducibility["official_revision_matches"]
    assert reproducibility["official_worktree_clean"]
    assert reproducibility["temview_revision_matches"]
    assert reproducibility["hidden_test_labels_accessed"] is False
    for relative, expected in schema["frozen_file_sha256"].items():
        assert sha256(ROOT / relative) == expected, relative
    for name in FIGURES:
        for extension in ("png", "svg", "pdf"):
            path = RESULTS / "figures" / f"{name}.{extension}"
            assert path.exists() and path.stat().st_size > 1000, path
    for name in ("PHASE3A3_FINAL_PHYSICS_REPORT.md", "PHYSICS_HANDOVER_TO_ML.md"):
        assert (RESULTS / name).exists() and (RESULTS / name).stat().st_size > 4000
    print("Phase 3A.3 verification passed: frozen 26-feature schema, 64 end-to-end sequences, 12 figure files, no leakage or predictions.")


if __name__ == "__main__":
    main()
