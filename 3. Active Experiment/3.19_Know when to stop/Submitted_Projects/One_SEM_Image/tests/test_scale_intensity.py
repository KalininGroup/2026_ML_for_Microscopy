"""Independent checks on integer image features, rank polarities and fixed sizes."""

from __future__ import annotations

import numpy as np
import pytest
import scale_votes as v
from scale_intensity import NAMES, choices, features
from scale_intensity_score import strongest


@pytest.mark.parametrize("shape", [(1, 1), (2, 6), (15, 11)])
def test_exact_boxes(shape: tuple[int, int]) -> None:
    """Compare every score with explicit clamping at the four image boundaries."""
    x = np.random.default_rng(16).integers(256, size=shape, dtype=np.uint8)
    result = features(x)
    for k in (5, 9):
        r = k // 2
        for (i, j), pixel in np.ndenumerate(x):
            total = sum(
                int(x[max(0, min(i + a, shape[0] - 1)), max(0, min(j + b, shape[1] - 1))])
                for a in range(-r, r + 1)
                for b in range(-r, r + 1)
            )
            assert result[f"box{k}"][i, j] == total
            assert result[f"local{k}"][i, j] == k * k * int(pixel) - total


def test_polarities() -> None:
    """Opposite rankings share the same quota and move in opposite directions."""
    image = np.array([[1, 2, 3], [7, 6, 5]], np.uint8)
    hard = dict.fromkeys(v.NAMES, image >= 5)
    hard["se"] = np.array([[True, False, False], [True, True, False]])
    options = choices(hard, "se", image)
    high, low = (NAMES.index(key) for key in ("raw_high", "raw_low"))
    for region, flips, ranks in options.values():
        assert flips.sum() == 1
        assert np.array_equal(ranks[high] > 0, image[region] == max(image[region]))
        assert np.array_equal(ranks[low] > 0, image[region] == min(image[region]))
        for row in ranks:
            assert np.count_nonzero(row == 1) <= 1 <= np.count_nonzero(row)


def test_ties_and_winners() -> None:
    """Do not confuse the best option with random ties and the best under perfect ties."""
    scores = [
        {"ranking": "a", "best": 8, "expected": 7.25},
        {"ranking": "b", "best": 10, "expected": 7},
        {"ranking": "c", "best": 10, "expected": 6.125},
    ]
    got = strongest(scores, 9)
    assert got["winner"] == "b;c"
    assert got["gain"] == -1
    assert got["expected_gain"] == 1.75


def test_plateau() -> None:
    """An 8-bit flat field has no resolution, including at the boundary."""
    x = np.full((17, 21), 255, np.uint8)
    for key, score in features(x).items():
        assert np.all(score == score[0, 0])
        if "local" in key:
            assert not score.any()
    with pytest.raises(ValueError, match="Invalid BSE"):
        features(x.astype(float))
