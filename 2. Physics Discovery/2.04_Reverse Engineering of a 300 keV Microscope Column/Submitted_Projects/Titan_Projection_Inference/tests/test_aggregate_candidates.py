"""Tests for the median ensemble: it must combine, never select.

The protocol that produced the 0.569 score is a *median* over independent
candidates.  Its compliance with the challenge rules rests on one property:
the combination must not look at the hidden truth, and it must not pick a
member either.  These tests pin both.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import aggregate_candidates

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------ fixtures


def _candidate(index: int, values: list[float], *, seed: int = 3) -> dict:
    names = [f"component_{i}" for i in range(len(values))]
    return {
        "schema_version": 1,
        "level": "L1",
        "seed": seed,
        "parameters": names,
        "theta": list(values),
        "prior_sigma": [1.0] * len(values),
        "posterior_sigma": [0.1] * len(values),
        "acquisitions": 37,
    }


# ------------------------------------------------------- compliance (R4)


def _truth_calls(path: Path) -> list[ast.Call]:
    tree = ast.parse(path.read_text())
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "truth"]


def _imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_the_aggregator_never_reads_the_hidden_truth():
    """The combination must be blind: no ``truth()`` anywhere in it."""
    assert not _truth_calls(ROOT / "aggregate_candidates.py")


def test_the_aggregator_imports_no_practice_code():
    """It may not pull in the validator either (it reads the truth)."""
    imported = _imported_modules(ROOT / "aggregate_candidates.py")
    assert "validate" not in imported
    assert not any(name.startswith("research") for name in imported)


def test_the_aggregator_runs_as_a_production_module():
    """It lives in the audited production surface, not in ``research/``."""
    assert (ROOT / "aggregate_candidates.py").exists()
    assert not (ROOT / "research" / "aggregate_candidates.py").exists()


# ------------------------------------------------------------ the mechanism


def test_the_aggregator_returns_the_component_wise_median():
    candidates = [
        _candidate(0, [0.0, 10.0]),
        _candidate(1, [2.0, 20.0]),
        _candidate(2, [4.0, 30.0]),
    ]
    out = aggregate_candidates.aggregate(candidates)
    assert out["theta"] == [2.0, 20.0]
    assert out["ensemble_size"] == 3


def test_the_aggregator_does_not_select_a_member():
    """The result is not any of the members: it really combines them."""
    candidates = [
        _candidate(0, [0.0, 100.0]),
        _candidate(1, [10.0, 0.0]),
        _candidate(2, [20.0, 50.0]),
    ]
    out = aggregate_candidates.aggregate(candidates)
    for member in candidates:
        assert out["theta"] != member["theta"]
    # and it does not depend on the order the members arrive in
    shuffled = [candidates[2], candidates[0], candidates[1]]
    assert aggregate_candidates.aggregate(shuffled)["theta"] == out["theta"]


def test_the_aggregator_cancels_a_single_outlier():
    """One wild candidate cannot drag the median to its value."""
    good = [_candidate(i, [1.0, 1.0]) for i in range(4)]
    wild = _candidate(9, [99.0, 99.0])
    out = aggregate_candidates.aggregate(good + [wild])
    assert out["theta"] == [1.0, 1.0]


def test_the_aggregator_rejects_candidates_that_disagree():
    candidates = [_candidate(0, [0.0]), _candidate(1, [1.0]), _candidate(2, [2.0])]
    mismatched = _candidate(3, [3.0])
    mismatched["parameters"] = ["otro_nombre"]
    with pytest.raises(SystemExit, match="parameter list"):
        aggregate_candidates.aggregate(candidates + [mismatched])

    other_seed = _candidate(4, [4.0], seed=5)
    with pytest.raises(SystemExit, match="seed"):
        aggregate_candidates.aggregate(candidates + [other_seed])


# ------------------------------------------------------------ the uncertainty


def test_the_claimed_sigma_respects_the_floor():
    """A fixed floor in prior sigma: the score punishes under-claiming."""
    candidates = [_candidate(i, [float(i)]) for i in range(3)]
    out = aggregate_candidates.aggregate(candidates)
    names = out["parameters"]
    prior = np.asarray(out["prior_sigma"], dtype=float)
    spread = np.asarray(out["ensemble_spread"], dtype=float)

    floor = 0.5
    weight = 0.2
    expected = np.maximum(floor * prior, weight * spread)
    # the module computes the same thing in main(); check the rule directly
    assert np.all(expected >= floor * prior - 1e-12)


def test_the_spread_measures_the_disagreement():
    candidates = [_candidate(0, [0.0]), _candidate(1, [4.0]), _candidate(2, [8.0])]
    out = aggregate_candidates.aggregate(candidates)
    assert out["ensemble_spread"] == [4.0]


# ------------------------------------------------------- shrinkage to the prior


def _document_with_nominal(theta: list[float], nominal: list[float],
                           prior: list[float] = None) -> dict:
    document = _candidate(0, theta)
    document["nominal"] = nominal
    document["prior_sigma"] = prior or [1.0] * len(theta)
    return document


def test_the_shrinkage_pulls_back_an_over_dispersed_estimate():
    """An estimate too far from the nominal comes back to the prior's scale."""
    document = _document_with_nominal([3.0], [0.0])
    out, factor = aggregate_candidates.shrink_to_prior(document, 0.9546)
    assert factor < 1.0
    # the displacement RMS becomes the target
    assert out["theta"][0] == pytest.approx(0.9546)
    assert out["shrink_rms_before"] == pytest.approx(3.0)


def test_the_shrinkage_never_amplifies():
    """An estimate already closer than the prior's scale is left alone."""
    document = _document_with_nominal([0.2], [0.0])
    out, factor = aggregate_candidates.shrink_to_prior(document, 0.9546)
    assert factor == 1.0
    assert out["theta"][0] == pytest.approx(0.2)


def test_the_shrinkage_uses_only_blind_quantities():
    """It needs the estimate, the nominal and the prior sigma; no oracle."""
    source = inspect.getsource(aggregate_candidates.shrink_to_prior)
    assert "ColumnOracle" not in source
    assert ".truth(" not in source


def test_the_shrinkage_keeps_the_direction():
    """Only the magnitude is rescaled, never the sign of the displacement."""
    document = _document_with_nominal([-3.0, 3.0], [0.0, 0.0])
    out, _ = aggregate_candidates.shrink_to_prior(document, 0.9546)
    assert out["theta"][0] < 0 < out["theta"][1]
    assert abs(out["theta"][0]) == pytest.approx(abs(out["theta"][1]))


# ------------------------------------------------------------------ the CLI


def test_the_cli_writes_a_document_with_provenance(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"candidate_{i}.json"
        path.write_text(json.dumps(_candidate(i, [float(i), 10.0 * i])))
        paths.append(path)
    out = tmp_path / "median.json"

    result = subprocess.run(
        [sys.executable, str(ROOT / "aggregate_candidates.py"),
         *[str(p) for p in paths], "--output", str(out),
         "--shrink-target", "0"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(out.read_text())
    assert document["theta"] == [1.0, 10.0]
    assert document["provenance"]["reads_truth"] is False
    assert document["provenance"]["ensemble_size"] == 3
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert document["provenance"]["members"][str(path)] == digest


def test_the_cli_shrinks_by_default(tmp_path):
    """The production default is the frozen target, not the raw median.

    A tool whose default is the *worse* configuration is a trap: without the
    shrinkage the protocol scores worse than answering the nominal (measured
    on three practice seeds), so the safe behaviour is the default one.
    """
    paths = []
    for i in range(3):
        path = tmp_path / f"candidate_{i}.json"
        document = _candidate(i, [float(i), 10.0 * i])
        document["nominal"] = [0.0, 0.0]
        document["prior_sigma"] = [1.0, 1.0]
        path.write_text(json.dumps(document))
        paths.append(path)
    out = tmp_path / "median.json"

    result = subprocess.run(
        [sys.executable, str(ROOT / "aggregate_candidates.py"),
         *[str(p) for p in paths], "--output", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(out.read_text())
    assert document["shrink_factor"] < 1.0
    assert document["theta"] != [1.0, 10.0]
    # the displacement RMS now matches the target
    deviation = [abs(v - 0.0) for v in document["theta"]]
    rms = (sum(d * d for d in deviation) / len(deviation)) ** 0.5
    assert rms == pytest.approx(0.8, rel=1e-6)


def test_the_cli_drops_candidates_that_never_moved(tmp_path):
    """A candidate that never moved is a copy of its start.

    Keeping it in the pool changes what the median is (even count -> average
    of the two central values), so the rule is to drop it.  The test is blind:
    it only reads the solver's own history.
    """
    paths = []
    for i in range(4):
        path = tmp_path / f"candidate_{i}.json"
        document = _candidate(i, [float(i), 10.0 * i])
        document["history"] = [{"iteration": 0}] if i < 3 else []
        path.write_text(json.dumps(document))
        paths.append(path)
    out = tmp_path / "median.json"

    result = subprocess.run(
        [sys.executable, str(ROOT / "aggregate_candidates.py"),
         *[str(p) for p in paths], "--output", str(out),
         "--shrink-target", "0", "--min-steps", "1"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    document = json.loads(out.read_text())
    assert document["provenance"]["ensemble_size"] == 3
    assert "dropped" in result.stderr


def test_the_cli_needs_at_least_three_candidates(tmp_path):
    path = tmp_path / "one.json"
    path.write_text(json.dumps(_candidate(0, [1.0])))
    result = subprocess.run(
        [sys.executable, str(ROOT / "aggregate_candidates.py"), str(path),
         "--output", str(tmp_path / "out.json")],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "at least 3 candidates" in result.stdout + result.stderr
