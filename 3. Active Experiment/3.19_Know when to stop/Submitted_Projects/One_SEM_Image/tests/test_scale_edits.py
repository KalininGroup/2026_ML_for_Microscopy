"""Validate exact pixel changes independently of the original confusion matrices."""

import itertools

import numpy as np
import pytest
from scale_edits import edits


def test_exhaustive_single_cell() -> None:
    """Compare every two by two label pattern to four possible class transitions."""
    for target in itertools.product((False, True), repeat=4):
        trace = np.array(target, dtype=bool).reshape(2, 2)
        for a, b in itertools.product((False, True), repeat=2):
            r = edits(np.full_like(trace, a), np.full_like(trace, b), trace, step=2)
            cell = r[-1]
            assert cell["area_shift_pp"] == (int(b) - int(a)) * 100
            assert cell["accuracy_shift_pp"] == 100 * ((trace == b).mean() - (trace == a).mean())
            assert cell["changed_half_occupied"] == int(sum(target) == 2 and a != b)
            assert sum(x["eligible_cells"] for x in r[:-1]) == 1
            assert sum(x["changed_pct"] is None for x in r[:-1]) == 2


def test_opposing_changes() -> None:
    """Check that both kinds of error can coexist in a single changed cell."""
    pattern = np.arange(4 * 16).reshape((4, 16))
    trace = np.concatenate(
        [
            np.zeros((4, 4), dtype=bool),
            pattern[:, :4] % 2 == 0,
            np.ones((4, 4), dtype=bool),
            pattern[:, 12:] > 42,
        ],
        axis=1,
    )
    first = np.repeat(np.array([[True, False, True, False]] * 4), 4, axis=1)
    other = ~first
    base, mixed, carbide, total = edits(first, other, trace)
    assert total["changed_cells"] == 4
    assert total["area_shift_pp"] == 0
    assert base["removed_excess_pixels"] == 16
    assert carbide["new_missed_pixels"] == 16
    assert mixed["recovered_pixels"] == int(trace[:, 4:8].sum() + trace[:, 12:].sum())
    assert total["corrected_pixels"] == int((first != trace).sum())
    assert total["newly_wrong_pixels"] == int((other != trace).sum())


def test_no_arbitrary_ranking() -> None:
    """Reject mixed reported cells, floating point masks and partial cells."""
    y = np.zeros((4, 4), dtype=bool)
    with pytest.raises(ValueError, match="not constant"):
        edits(y, np.eye(4, dtype=bool), y)
    with pytest.raises(ValueError, match="Incompatible"):
        edits(y, y.astype(float), y)
    with pytest.raises(ValueError, match="Incompatible"):
        edits(y, y, y, step=3)
