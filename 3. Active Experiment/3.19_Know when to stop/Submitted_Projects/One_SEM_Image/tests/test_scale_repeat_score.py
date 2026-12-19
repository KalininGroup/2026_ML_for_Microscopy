"""Check the exact paired field resampling and the comparison across execution numbers."""

from __future__ import annotations

import itertools
from statistics import fmean

import numpy as np
import pytest
from scale_repeat_score import distribution, paired_interval, pairs


def test_strata() -> None:
    """A direct enumeration exercises repeats, ties and unequal stratum counts."""
    strata = [[-0.8, 0.1, 0.1], [1.5, 0.6], [0.2, 0.4]]
    samples = [[fmean(v) for v in itertools.product(s, repeat=len(s))] for s in strata]
    all_means = [fmean(z) for z in itertools.product(*samples)]
    low, high, size = paired_interval(strata)
    assert size == len(all_means)
    assert [low, high] == pytest.approx(
        np.quantile(all_means, [0.025, 0.975], method="inverted_cdf")
    )
    assert sum(count for _, count in distribution([2, 4, 6, 8])) == 4**4
    with pytest.raises(ValueError, match="four fields"):
        distribution([])


def test_same_fields() -> None:
    """A million resamples of a constant difference cannot create new specimens."""
    assert paired_interval([[2.0] * 4, [0.0] * 4, [-5.0] * 4]) == (-1.0, -1.0, 4**12)


def test_stability_uses_masks_and_paired_identities() -> None:
    """An identical fraction does not imply an identical mask."""
    row = {
        "case": "a",
        "specimen": "A",
        "policy": "low_512",
        "seed": 1701,
        "image_ids": [21],
        "prediction_fraction": 0.25,
        "reference_fraction": 0.23,
        "error_pp": 2.0,
        "mask": "m",
        "iou": 0.7,
    }
    source = {
        ("a", 1701, "low_512"): dict(row),
        ("a", 1701, "both_256"): {**row, "error_pp": 4.0, "image_ids": [21, 22]},
    }
    r = pairs(2, [{**row, "mask": "n"}], source)[0]
    assert not r["same_mask"]
    assert r["same_fraction"]
    assert r["difference_pp"] == -2
    with pytest.raises(ValueError, match="pair"):
        pairs(3, [{**row, "image_ids": [22]}], source)
