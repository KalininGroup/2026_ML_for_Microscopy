import numpy as np
import pytest

from src.segmentation.boundary_core import partition_pair
from src.segmentation.marker_refinement import (
    gradient_relief,
    merge_weak_boundaries,
    watershed_with_markers,
)


def _image():
    yy, xx = np.mgrid[:36, :50]
    return np.exp(-((xx - 14) ** 2 + (yy - 18) ** 2) / 55) + np.exp(-((xx - 36) ** 2 + (yy - 18) ** 2) / 55)


def test_relief_matches_boundary_core_and_zero_distance_reproduces_baseline():
    image = _image()
    pair, expected, _ = partition_pair(image, sigma=1.3, depth=0.03)
    relief = gradient_relief(image, 1.3)
    np.testing.assert_array_equal(relief, expected)
    partition, kept, raw = watershed_with_markers(relief, depth=0.03, min_distance=0)
    np.testing.assert_array_equal(partition, pair["single_scale"])
    np.testing.assert_array_equal(kept, raw)
    flat = np.zeros((8, 11))
    labels, _, _ = watershed_with_markers(flat, depth=0.1, min_distance=0)
    np.testing.assert_array_equal(labels, np.ones_like(flat, dtype=np.int32))


def test_positive_distance_spaces_representatives_euclidean():
    relief = np.ones((35, 45), dtype=float)
    relief[3:-3:5, 3:-3:6] = 0
    _, kept, raw = watershed_with_markers(relief, depth=0.2, min_distance=7)
    assert len(kept) <= len(raw)
    for i, point in enumerate(kept):
        distances = np.sqrt(np.sum((kept[i + 1 :] - point) ** 2, axis=1))
        assert np.all(distances >= 7)


def test_weak_merge_keeps_strong_boundary_and_disallows_chains():
    labels = np.tile(np.repeat([1, 2, 3], 4), (6, 1))
    relief = np.zeros(labels.shape, dtype=float)
    # Boundary 1/2 is weak; 2/3 is strong.
    relief[:, 3:5] = 0.1
    relief[:, 7:9] = 0.9
    result, merged = merge_weak_boundaries(labels, relief, threshold=0.5, min_contacts=3)
    assert merged[0]["first_label"] == 1
    assert merged[0]["second_label"] == 2
    assert merged[0]["mean_edge"] == pytest.approx(0.1)
    assert merged[0]["contacts"] == 6
    assert np.all(result[:, :8] == 1)
    assert np.all(result[:, 8:] == 2)

    all_weak = np.zeros_like(relief)
    result, merged = merge_weak_boundaries(labels, all_weak, threshold=0.5, min_contacts=3)
    assert len(merged) == 1
    assert len(np.unique(result)) == 2
