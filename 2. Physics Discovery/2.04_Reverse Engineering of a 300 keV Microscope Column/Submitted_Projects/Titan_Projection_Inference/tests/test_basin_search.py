"""Tests for the prior-volume (basin search) diagnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from mlm3.column_oracle.identifiability import NominalModel

import fit
from research import basin_search

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts" / "basin_search_seed3_v1.json"


@pytest.fixture(scope="module")
def box() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = NominalModel("L1")
    model.set_params({})
    names = fit.parameter_names(model)
    return fit.prior_box(model, names)


def test_prior_sampler_is_reproducible_and_stays_in_the_box(box):
    nom, sig, lo, hi = box
    first = basin_search.sample_prior(nom, sig, lo, hi, 64, 20261215)
    again = basin_search.sample_prior(nom, sig, lo, hi, 64, 20261215)
    other = basin_search.sample_prior(nom, sig, lo, hi, 64, 7)

    assert first.shape == (64, len(nom))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert np.all(first >= lo) and np.all(first <= hi)
    deviation = np.abs(first - nom) / sig
    assert float(deviation.max()) <= 2.5 + 1e-12
    # The sampler must actually explore: a degenerate draw would make the
    # prior-volume conclusion meaningless.
    assert float(np.mean(deviation)) > 0.3


def test_empty_sample_is_well_formed(box):
    nom, sig, lo, hi = box
    assert basin_search.sample_prior(nom, sig, lo, hi, 0, 1).shape == (0, len(nom))


def test_spearman_is_one_for_identical_and_zero_for_reversed_ranks():
    values = np.array([3.0, 1.0, 2.0, 5.0, 4.0])
    assert basin_search.spearman(values, values) == pytest.approx(1.0)
    assert basin_search.spearman(values, -values) == pytest.approx(-1.0)
    assert basin_search.spearman(values[:2], values[:2]) is None


@pytest.mark.skipif(not ARTIFACT.exists(), reason="basin search not run yet")
def test_basin_search_artifact_matches_its_sources():
    document = json.loads(ARTIFACT.read_text())
    # The run and the observables live in outputs/, which is not versioned:
    # provenance can only be checked on the machine that produced them.
    run_inputs = (ROOT / document["run"] / "manifest.json",
                  ROOT / document["observables_document"]["path"])
    if not all(path.exists() for path in run_inputs):
        pytest.skip("local run inputs (outputs/) not available")
    for name, expected in document["source_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name
    for name, expected in document["reference_artifacts_sha256"].items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        assert actual == expected, name
    obs = document["observables_document"]
    assert hashlib.sha256((ROOT / obs["path"]).read_bytes()).hexdigest() == obs["sha256"]
    assert obs["extraction_mode"] == "fast_single"
    assert obs["extraction_variants"] == 1
    run = ROOT / document["run"]
    assert hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest() == \
        document["manifest_sha256"]


@pytest.mark.skipif(not ARTIFACT.exists(), reason="basin search not run yet")
def test_basin_search_reproduces_the_versioned_objective_costs():
    document = json.loads(ARTIFACT.read_text())
    points = {p["label"]: p for p in document["points"] if p["sample_index"] < 0}
    # Same acquisition, same objective, same operator as the versioned
    # objective diagnostic: the numbers must agree to the printed precision.
    # The absolute values are the ones measured with the current objective
    # (the mask guard no longer deletes entries the candidate gains), so they
    # are pinned here: if fit.py or calibrate.py change, the artifact has to be
    # regenerated and these numbers updated with it.
    assert points["archivado_accuracy_0_5203"]["data_cost"] == pytest.approx(
        228.683, rel=1e-4)
    assert points["clean_pre_v2_model"]["data_cost"] == pytest.approx(
        505259.0, rel=1e-4)
    assert points["nominal"]["data_cost"] == pytest.approx(1.53742e7, rel=1e-4)
    assert points["archivado_accuracy_0_5203"]["mask_complete"] is True
    assert points["archivado_accuracy_0_5203"]["median_abs_residual_sigma"] < 2.0


@pytest.mark.skipif(not ARTIFACT.exists(), reason="basin search not run yet")
def test_basin_search_reports_the_prior_volume_it_measured():
    document = json.loads(ARTIFACT.read_text())
    summary = document["summary"]
    assert summary["n_prior_samples"] == 128
    assert summary["n_points"] == summary["n_prior_samples"] + summary["n_reference_points"]
    assert summary["n_reference_points"] == 5
    assert summary["seconds_per_point"] > 0
    # Every reported residual must be a real number, not a silent NaN/None.
    residuals = [p["median_abs_residual_sigma"] for p in document["points"]]
    assert all(value is not None and np.isfinite(value) for value in residuals)
