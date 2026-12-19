from itertools import combinations, permutations

import numpy as np
import pytest

from atoms_challenge.metrics import localization_metrics, match_coordinates, sparse_match


def exhaustive_match(predicted, reference, tolerance):
    """Small independent oracle, prioritizing cardinality and then total error."""
    for count in range(min(len(predicted), len(reference)), 0, -1):
        possible = []
        for left in combinations(predicted, count):
            for right in permutations(reference, count):
                distances = np.linalg.norm(np.asarray(left) - np.asarray(right), axis=1)
                if np.all(distances <= tolerance):
                    possible.append(distances.sum())
        if possible:
            return count, min(possible)
    return 0, 0.0


def test_matching_agrees_with_exhaustive_oracle_on_small_random_cases():
    rng = np.random.default_rng(4118)
    for _ in range(100):
        predicted = rng.integers(0, 8, size=(rng.integers(0, 5), 2))
        reference = rng.integers(0, 8, size=(rng.integers(0, 5), 2))
        tolerance = rng.choice([1.0, 2.0, 3.0])
        expected_count, expected_distance = exhaustive_match(predicted, reference, tolerance)
        pairs, distances = match_coordinates(predicted, reference, tolerance)
        assert pairs.shape == (expected_count, 2)
        assert len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1])) == expected_count
        assert np.all(distances <= tolerance)
        assert distances.sum() == pytest.approx(expected_distance)
        if len(predicted) and len(reference):
            sparse_pairs, sparse_errors = sparse_match(predicted, reference, tolerance)
            assert sparse_pairs.shape == (expected_count, 2)
            assert sparse_errors.sum() == pytest.approx(expected_distance)


def test_large_sparse_matching_preserves_exact_and_boundary_edges():
    predicted = np.column_stack((np.arange(1800) * 10, np.zeros(1800)))
    reference = predicted.copy()
    reference[1::2, 1] = 2
    pairs, errors = match_coordinates(predicted, reference, tolerance=2)
    np.testing.assert_array_equal(pairs[:, 0], pairs[:, 1])
    assert len(pairs) == 1800
    np.testing.assert_array_equal(errors[1::2], 2)
    np.testing.assert_array_equal(errors[::2], 0)


@pytest.mark.parametrize(
    ("predicted", "reference", "counts", "f1"),
    [
        ([], [], (0, 0, 0), 1.0),
        ([], [[0, 0]], (0, 0, 1), 0.0),
        ([[0, 0]], [], (0, 1, 0), 0.0),
        ([[0, 0], [0, 0]], [[0, 0]], (1, 1, 0), 2 / 3),
        ([[0, 0]], [[2, 0]], (1, 0, 0), 1.0),
        ([[0, 0]], [[2.00001, 0]], (0, 1, 1), 0.0),
    ],
)
def test_detection_metrics_respect_empty_duplicate_and_boundary_cases(
    predicted, reference, counts, f1
):
    accuracy = localization_metrics(predicted, reference, tolerance=2.0, pixel_size_nm=0.1)
    assert (accuracy["tp"], accuracy["fp"], accuracy["fn"]) == counts
    assert accuracy["f1"] == pytest.approx(f1)
    if accuracy["tp"]:
        assert accuracy["mean_error_nm"] == pytest.approx(0.1 * accuracy["mean_error_px"])
    else:
        assert accuracy["mean_error_px"] is accuracy["mean_error_nm"] is None


def test_localization_counts_flat_pairs_consistently():
    import pytest

    from atoms_challenge.metrics import localization_metrics

    metrics = localization_metrics([1, 2, 8, 9], [1, 2], tolerance=1)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 1, 0)
    with pytest.raises(ValueError, match="shape"):
        localization_metrics([[1, 2, 3], [4, 5, 6]], [[1, 2]])
