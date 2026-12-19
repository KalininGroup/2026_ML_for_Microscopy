"""Verify the same field- and voltage-balanced objective for every oracle split."""

from __future__ import annotations

import numpy as np
from scale_stratified import PARTS, partition


def test_unequal_acquisition_counts() -> None:
    """A second microscope in only one field must not change its optimisation weight."""
    rows = [
        {"fold": f, "voltage": v, "roi": roi}
        for v in (5000, 20000)
        for f, roi in (("01", "a"), ("01", "a"), ("02", "b"), ("12", "c"))
    ]
    blocks, weights = partition(rows, list(range(8)))
    assert weights[0].tolist() == [1, 1, 2, 2, 1, 1, 2, 2]
    for name, n in zip(PARTS, (1, 2, 3, 6), strict=True):
        idx = [i for i, x in enumerate(blocks) if x["split"] == name]
        assert len(idx) == n
        assert np.array_equal(weights[idx].sum(0), weights[0])
