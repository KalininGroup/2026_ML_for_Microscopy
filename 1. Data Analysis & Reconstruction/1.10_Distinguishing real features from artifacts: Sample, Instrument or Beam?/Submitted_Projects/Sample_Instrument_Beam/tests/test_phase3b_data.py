"""Dataset integrity, frozen-schema and case/label alignment tests."""

from __future__ import annotations

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.phase3b.config import CASES_CSV, DATA, DEV_LABELS_CSV, FROZEN_SCHEMA_JSON, ORIGINS, PHASE3A_DEV_EXCHANGE_CSV, ROOT
from src.phase3b.data import SchemaError, load_dev, load_schema, verify_feature_table

PINNED_OFFICIAL = "8cc3755640e0c2b881a4c56113390a2a989ed2cc"


def test_official_submodule_pinned():
    head = subprocess.run(["git", "-C", str(ROOT / "official"), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert head == PINNED_OFFICIAL


def test_official_dataset_complete():
    cases = pd.read_csv(CASES_CSV)
    assert len(cases) == 90 and cases["case"].is_unique
    assert (cases.split == "dev").sum() == 30 and (cases.split == "test").sum() == 60
    assert sorted(cases["case"]) == [f"case-{i:03d}" for i in range(90)]
    for row in cases.itertuples():
        z = np.load(DATA / row.file)
        assert z["frames"].shape == (5, 112, 112)
        assert z["stage_nm"].shape == (5, 2)
    assert set(cases.frame_interval_s) == {2.0}


def test_dev_labels_balanced_and_aligned():
    labels = pd.read_csv(DEV_LABELS_CSV)
    cases = pd.read_csv(CASES_CSV)
    assert labels["case"].is_unique and len(labels) == 30
    assert set(labels["case"]) == set(cases.loc[cases.split == "dev", "case"])
    assert labels["origin"].value_counts().to_dict() == {o: 10 for o in ORIGINS}
    # No test case may ever appear in the label file.
    assert not set(labels["case"]) & set(cases.loc[cases.split == "test", "case"])


def _sha_any_eol(path) -> set[str]:
    """SHA-256 of a file as checked out (LF) and as written on Windows (CRLF)."""
    raw = path.read_bytes()
    return {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest()}


def test_frozen_phase3a_files_unchanged():
    """Frozen Phase 3A.3 inputs must match their recorded checksums (modulo CRLF/LF)."""
    manifest = json.loads((ROOT / "results" / "phase3a3" / "reproducibility_manifest.json").read_text())
    for rel, digest in manifest["frozen_file_sha256"].items():
        assert digest in _sha_any_eol(ROOT / rel), f"{rel} differs from its frozen checksum"


def test_frozen_schema_structure():
    schema = load_schema()
    assert len(schema["numeric"]) == 26 and len(schema["phase2"]) == 20 and len(schema["phase3a"]) == 6


def test_dev_exchange_table_contract_and_label_join():
    data = load_dev()
    assert data.X.shape == (30, 26)
    assert list(data.X.columns) == load_schema()["numeric"]
    labels = pd.read_csv(DEV_LABELS_CSV).set_index("case")["origin"]
    assert (labels.loc[data.cases].to_numpy() == data.y).all()
    assert "specimen" not in data.X.columns


def test_schema_violations_detected():
    schema = load_schema()
    table = pd.read_csv(PHASE3A_DEV_EXCHANGE_CSV)
    cases = table["case"].tolist()
    verify_feature_table(table, schema, cases)
    with pytest.raises(SchemaError):
        verify_feature_table(table.assign(origin="sample"), schema, cases)
    with pytest.raises(SchemaError):
        verify_feature_table(table[table.columns[::-1]], schema, cases)
    with pytest.raises(SchemaError):
        verify_feature_table(pd.concat([table, table.iloc[:1]]), schema, cases + [cases[0]])
    bad = table.copy()
    bad.loc[0, schema["numeric"][0]] = np.nan
    with pytest.raises(SchemaError):
        verify_feature_table(bad, schema, cases)
