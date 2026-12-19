"""Paired counts for changing the grid, detector or dwell at the same field."""

from __future__ import annotations

from typing import Any

import pytest
from scale_native_score import SIDES, changes, policies

_TRANSITIONS = [(True, False), (False, True), (True, True), (False, False)]


@pytest.mark.parametrize("policy", ["se_only_512", "both_512", "long_512", "low_1024"])
def test_corrected_and_new_errors_are_separate(policy: str) -> None:
    """A fixed total can hide different fields falling outside tolerance."""
    rows: list[dict[str, Any]] = []
    for case, (before, after) in enumerate(_TRANSITIONS):
        for seed in (0, 1702):
            for name, miss in (("low_512", before), (policy, after)):
                rows.append(
                    {
                        "cohort": "starter",
                        "specimen": "as-cast" if case < 2 else "water-quenched",
                        "case": case,
                        "policy": name,
                        "miss": miss and not seed,
                        "seed": seed,
                    }
                )
    result = {(r["seed"], r["specimen"]): r for r in changes(rows)}
    assert len(result) == 6
    assert result[0, "all"] == {
        "cohort": "starter",
        "specimen": "all",
        "seed": 0,
        "initial": "low_512",
        "final": policy,
        "corrected": 1,
        "introduced": 1,
        "persistent": 1,
        "both_correct": 1,
    }
    assert result[0, "as-cast"]["introduced"] == 1
    assert result[0, "water-quenched"]["persistent"] == 1
    assert result[1702, "all"]["both_correct"] == 4


def test_paired_grid_names() -> None:
    """Keep reading a 512-trained model at 1024 distinct from training at 1024."""
    assert set(SIDES) == {512, 1024}
    assert policies(512)[-1] == "train_512_grid_1024_tile_0"
    assert policies(1024)[-1] == "train_1024_grid_512_tile_0"
