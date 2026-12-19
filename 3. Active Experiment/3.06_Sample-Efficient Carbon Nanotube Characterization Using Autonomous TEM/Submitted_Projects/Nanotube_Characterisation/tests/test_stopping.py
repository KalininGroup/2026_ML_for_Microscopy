"""Tests for the acquisition-stopping logic (review recommendation 3).

These exercise ``experiment`` without the simulator by stubbing the three
operator-facing helpers (``acquire``, ``measure``, ``scout_targets``) so no
image data or temtwin runtime is needed.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

import agent as A


class FakeScope:
    """Minimal scope: tracks instrument time, ignores optics settings."""
    def __init__(self):
        self.t = 0.0

    def set(self, _):
        pass

    def move_to(self, *_, dt=0.0):
        self.t += dt

    def acquire(self, exposure_s):
        self.t += exposure_s
        return SimpleNamespace(
            data=np.zeros((8, 8)), dx=1e-10,
            console={"obs.stage_x": 0.0, "obs.stage_y": 0.0})


@pytest.fixture
def no_targets(monkeypatch):
    """Every survey finds nothing and every field measures nothing."""
    monkeypatch.setattr(A, "acquire", lambda scope, xy, optics, offset=(0.0, 0.0): scope.acquire(optics.exposure_s))
    monkeypatch.setattr(A, "scout_targets", lambda *a, **k: [])
    monkeypatch.setattr(A, "measure", lambda *a, **k: [])


def _events(records):
    return [r[3] for r in records[1:]]  # skip the initial "prior" record


def test_survey_cap_returns_prior_early(no_targets):
    prior = np.linspace(0.5, 5.0, 1000)
    _, records, _ = A.experiment(
        FakeScope(), prior, policy="active", frames=12, seed=1,
        max_empty_surveys=3)
    events = _events(records)
    # Should stop after 3 consecutive empty surveys instead of burning 12 frames.
    assert events.count("survey") == 3
    assert len(events) == 3


def test_no_cap_uses_full_budget(no_targets):
    prior = np.linspace(0.5, 5.0, 1000)
    _, records, _ = A.experiment(
        FakeScope(), prior, policy="active", frames=12, seed=1,
        max_empty_surveys=None)
    # Without a cap it runs the full 12-frame budget.
    assert len(_events(records)) == 12


def test_cap_only_counts_consecutive_empties(monkeypatch):
    # First survey finds a target, the rest find none; the counter must reset.
    calls = {"n": 0}

    def scout(*a, **k):
        calls["n"] += 1
        return [(0.0, 0.0)] if calls["n"] == 1 else []

    monkeypatch.setattr(A, "acquire", lambda scope, xy, optics, offset=(0.0, 0.0): scope.acquire(optics.exposure_s))
    monkeypatch.setattr(A, "scout_targets", scout)
    monkeypatch.setattr(A, "measure", lambda *a, **k: [])

    prior = np.linspace(0.5, 5.0, 1000)
    _, records, _ = A.experiment(
        FakeScope(), prior, policy="active", frames=12, seed=1,
        max_empty_surveys=2)
    # The first survey's target is imaged (a "target" frame appears), so the
    # run does not simply stop after two surveys.
    assert "target" in _events(records)


def test_cap_does_not_affect_prior_policy(no_targets):
    # The prior policy never surveys; the cap must be a no-op for it.
    prior = np.linspace(0.5, 5.0, 1000)
    _, records, _ = A.experiment(
        FakeScope(), prior, policy="fixed", frames=4, seed=1,
        max_empty_surveys=1)
    assert all(e == "field" for e in _events(records))
    assert len(_events(records)) == 4
