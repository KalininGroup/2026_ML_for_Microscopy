"""Tests for the reduced-observable Fisher diagnostic."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

import diagnose_observables as diagnostic


def test_current_specs_match_the_fit_and_convert_angle_to_radians():
    specs = diagnostic.observable_specs("L1")
    core = specs["fit_core"]
    full = specs["fit_full"]

    assert core.indices == (4, 5, 9)
    assert full.indices == (4, 5, 9, 8, 10)
    assert core.sigma == (6e-7, 6e-7, 1e-3)
    assert full.sigma[-1] == pytest.approx(0.08 * math.pi / 180.0)
    assert len(full.indices) == len(full.sigma)


def test_sensitivity_specs_share_coordinates_but_change_noise():
    specs = diagnostic.observable_specs("L1")
    full = specs["fit_full"]
    official = specs["fit_full_official_noise"]
    empirical = specs["fit_full_centroid_angle_sensitivity"]

    assert full.indices == official.indices == empirical.indices
    assert official.sigma[0] == 28e-6
    assert official.sigma[-1] == 1e-3
    assert empirical.sigma[0] == 5.6e-6
    assert empirical.sigma[-1] == pytest.approx(0.2 * math.pi / 180.0)


def test_only_l1_is_supported_by_the_reduced_diagnostic():
    with pytest.raises(ValueError, match="L1 only"):
        diagnostic.observable_specs("L2")


def test_provenance_records_code_and_dependencies():
    provenance = diagnostic._provenance()
    assert "commit" in provenance["code"]
    assert set(provenance["dependencies"]) == {"MLM3_Challenges", "EDMORE"}
    assert set(provenance["source_file_sha256"]) == {
        "diagnose_observables.py", "fit.py", "design.py"
    }
    assert set(provenance["numerical_dependency_sha256"]) == {
        "MLM3_column_oracle", "EDMORE_column_oracle", "EDMORE_emtwin_python_tree"
    }
    assert provenance["numpy"]


def test_posterior_helper_matches_an_independent_precision_formula():
    jacobian = np.asarray([[2.0, 0.0], [0.0, 4.0]])
    prior = np.asarray([0.5, 2.0])
    result = diagnostic._posterior_from_jacobian(jacobian, prior)

    expected = np.sqrt(np.diag(np.linalg.inv(
        jacobian.T @ jacobian + np.diag(1.0 / prior ** 2)
    )))
    assert np.allclose(result, expected)


def test_json_conversion_handles_numpy_values():
    value = {
        "array": np.asarray([1.0, 2.0]),
        "scalar": np.float64(3.0),
        "nested": [np.int64(4)],
    }
    assert diagnostic._jsonable(value) == {
        "array": [1.0, 2.0],
        "scalar": 3.0,
        "nested": [4],
    }


def test_versioned_artifact_matches_current_numerical_sources():
    artifact = json.loads(
        (Path(diagnostic.__file__).parent / "artifacts" / "observable_fisher_L1.json").read_text()
    )
    for name, expected in artifact["provenance"]["source_file_sha256"].items():
        actual = hashlib.sha256(
            (Path(diagnostic.__file__).parent / name).read_bytes()
        ).hexdigest()
        assert actual == expected


def test_diagnostic_never_calls_truth():
    source = Path(diagnostic.__file__).read_text()
    tree = ast.parse(source)
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "truth"
        for node in ast.walk(tree)
    )
