"""Tests for the member generator: the ensemble's diversity axes.

The median only works if the members fail on *different* parameters, so the
generator has to be able to vary the runs along more than one axis: the
extraction operator of the real observables, the observable set, the number of
calibration seeds, the calibration operator and the iteration budget.

These tests pin the parsing of those axes and the fact that the member's own
iteration budget really reaches the solver.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

import ensemble_members

ROOT = Path(__file__).resolve().parent.parent


def test_the_three_field_spec_still_works():
    member = ensemble_members.parse_member("ensemble:core:3")
    assert member == {"operator": "ensemble", "obs_set": "core", "n_seeds": 3,
                      "calibration": "fast", "iterations": None}


def test_the_calibration_axis_is_independent():
    member = ensemble_members.parse_member("fast:full:2:ensemble")
    assert member["operator"] == "fast"
    assert member["obs_set"] == "full"
    assert member["n_seeds"] == 2
    assert member["calibration"] == "ensemble"
    assert member["iterations"] is None


def test_the_iteration_budget_is_a_member_level_axis():
    """Two members may differ only in how long they are allowed to run.

    This is the axis the validated gate used (a six-iteration continuation of
    the four-iteration run) and the one the production pipeline could not
    express before.
    """
    member = ensemble_members.parse_member("ensemble:core:3:fast:6")
    assert member["iterations"] == 6
    assert member["calibration"] == "fast"


@pytest.mark.parametrize("spec", ["ensemble:core", "ensemble:core:3:fast:0",
                                  "ensemble:core:3:fast:many", "bogus:core:3",
                                  "ensemble:bogus:3", "ensemble:core:3:bogus"])
def test_a_bad_spec_is_rejected(spec):
    with pytest.raises(SystemExit):
        ensemble_members.parse_member(spec)


def test_the_member_iterations_reach_the_solver():
    """The parsed budget has to be the one the solver runs with."""
    source = inspect.getsource(ensemble_members.main)
    assert "iterations=iterations" in source
    # the member's own budget, not the global one
    assert 'member["iterations"] or args.iterations' in source


def test_the_generator_never_reads_the_hidden_truth():
    """The ensemble members are production candidates: no truth() call."""
    tree = ast.parse((ROOT / "ensemble_members.py").read_text())
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
             and node.func.attr == "truth"]
    assert not calls
