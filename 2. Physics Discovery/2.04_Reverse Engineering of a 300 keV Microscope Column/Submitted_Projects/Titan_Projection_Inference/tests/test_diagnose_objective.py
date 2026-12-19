"""Regression checks for the versioned direct-objective diagnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts" / "diagnose_objective_v3.json"


def test_versioned_objective_diagnostic_matches_its_sources():
    document = json.loads(ARTIFACT.read_text())
    for name, expected in document["source_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name


def test_current_v4_baseline_is_versioned_and_degenerate():
    root = ROOT / "artifacts"
    summary = json.loads((root / "current_v4_L1_seed3_summary.json").read_text())
    artifact = root / summary["artifact"]
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == summary["artifact_sha256"]
    model = summary["model_stage"]
    assert model["accuracy"] == pytest.approx(0.11506871010713275)
    assert model["total_at_floor_0_4"] < 0.2
    assert model["every_iteration_touched_prior_box_boundary"] is True
    assert model["worse_than_seed3_nominal_baseline"] is True

    direct = summary["direct_stage"]
    direct_artifact = root / direct["artifact"]
    assert hashlib.sha256(direct_artifact.read_bytes()).hexdigest() == direct["artifact_sha256"]
    assert direct["accepted_steps"] == 0
    assert direct["accuracy"] == pytest.approx(model["accuracy"])


def test_archived_theta_dominates_the_clean_baseline_in_the_same_objective():
    cases = json.loads(ARTIFACT.read_text())["cases"]
    archived = cases["archived_theta_accuracy_0_5203"]["data_cost"]
    baseline = cases["clean_pre_v2_model_theta"]["data_cost"]
    nominal = cases["nominal"]["data_cost"]
    # The archived theta dominates the clean baseline by more than three orders
    # of magnitude in the *current* objective: the information is in the data,
    # the failure was the solver.  The absolute values are pinned because the
    # artifact is versioned: if fit.py or calibrate.py change, the artifact has
    # to be regenerated and these numbers updated with it.
    assert archived == pytest.approx(228.683, rel=1e-4)
    assert baseline == pytest.approx(505259.0, rel=1e-4)
    assert nominal == pytest.approx(1.53742e7, rel=1e-4)
    assert archived < baseline / 1000.0
    assert archived < nominal / 1000.0
    assert baseline > 100000.0


def test_the_versioned_diagnostic_names_the_code_it_was_measured_with():
    document = json.loads(ARTIFACT.read_text())
    assert set(document["source_sha256"]) == {
        "fit.py", "calibrate.py", "research/diagnose_objective.py"}
    for name, expected in document["reference_artifacts_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name
