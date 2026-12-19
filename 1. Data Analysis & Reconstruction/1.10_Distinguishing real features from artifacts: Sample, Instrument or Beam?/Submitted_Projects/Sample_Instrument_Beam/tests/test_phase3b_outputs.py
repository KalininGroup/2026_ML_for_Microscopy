"""Prediction-format validation, feature reproducibility and dev/test alignment tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.phase3b.config import CASES_CSV, DATA, FEATURES_DIR, ROOT, SUBMISSION_DIR
from src.phase3b.data import load_schema, load_test
from src.phase3b.feature_sets import load_dev_dataset, load_test_dataset
from src.phase3b.predict import SubmissionError, validate_submission
from src.phase3b.supplementary import SUPPLEMENTARY_FEATURES, extract_case

TEST_CASES = sorted(pd.read_csv(CASES_CSV).query("split == 'test'")["case"])


def _write(tmp_path, rows, header="case,origin"):
    path = tmp_path / "predictions.csv"
    path.write_text("\n".join([header, *[f"{c},{o}" for c, o in rows]]) + "\n")
    return path


def test_valid_submission_passes(tmp_path):
    report = validate_submission(_write(tmp_path, [(c, "sample") for c in TEST_CASES]))
    assert report["rows"] == 60 and report["unique_cases"] == 60


@pytest.mark.parametrize("mutate", ["duplicate", "missing", "bad_label", "dev_case", "header"])
def test_invalid_submissions_rejected(tmp_path, mutate):
    rows = [(c, "beam") for c in TEST_CASES]
    header = "case,origin"
    if mutate == "duplicate":
        rows[1] = rows[0]
    elif mutate == "missing":
        rows = rows[:-1]
    elif mutate == "bad_label":
        rows[0] = (rows[0][0], "artifact")
    elif mutate == "dev_case":
        rows[0] = ("case-001", "beam")
    elif mutate == "header":
        header = "case,label"
    with pytest.raises(SubmissionError):
        validate_submission(_write(tmp_path, rows, header))


def test_supplementary_extraction_reproducible():
    """Re-extract two dev cases and compare with the frozen v1 table."""
    stored = pd.read_csv(FEATURES_DIR / "dev_features_supplementary.csv").set_index("case")
    cases = pd.read_csv(CASES_CSV).set_index("case")
    for case in ("case-073", "case-076"):
        z = np.load(DATA / cases.loc[case, "file"])
        values = extract_case(z["frames"], z["stage_nm"], float(cases.loc[case, "pixel_A"]))
        for name in SUPPLEMENTARY_FEATURES:
            assert np.isclose(values[name], stored.loc[case, name], rtol=1e-6, atol=1e-8), (case, name)


def test_supplementary_tables_complete_and_label_free():
    for split, n in (("dev", 30), ("test", 60)):
        table = pd.read_csv(FEATURES_DIR / f"{split}_features_supplementary.csv")
        assert len(table) == n and table["case"].is_unique
        assert np.isfinite(table[SUPPLEMENTARY_FEATURES].to_numpy()).all()
        assert not {"origin", "label", "prediction"} & set(table.columns)


def test_test_features_follow_frozen_schema_and_align_with_dev():
    test = load_test()
    assert list(test.X.columns) == load_schema()["numeric"]
    assert sorted(test.cases) == TEST_CASES
    assert test.y is None
    for name in ("F26", "S", "F26_S"):
        assert list(load_dev_dataset(name).X.columns) == list(load_test_dataset(name).X.columns)


def test_test_phase2_columns_match_committed_phase2_table():
    """The 20 Phase 2 columns of the test table are copied unchanged from the committed Phase 2 table."""
    test = pd.read_csv(FEATURES_DIR / "test_features_frozen26.csv").set_index("case")
    phase2 = pd.read_csv(ROOT / "results" / "phase2" / "features_v2_all_cases.csv").set_index("case")
    names = load_schema()["phase2"]
    assert np.allclose(test[names].to_numpy(), phase2.loc[test.index, names].to_numpy(), rtol=1e-12, atol=1e-15)


@pytest.mark.skipif(not (SUBMISSION_DIR / "predictions.csv").exists(), reason="submission not generated yet")
def test_final_submission_valid():
    report = validate_submission(SUBMISSION_DIR / "predictions.csv")
    assert report["rows"] == 60
    manifest = json.loads((ROOT / "results" / "phase3b" / "final" / "final_model_manifest.json").read_text())
    assert manifest["test_labels_accessed"] is False
    assert manifest["trained_on"]["n_cases"] == 30
