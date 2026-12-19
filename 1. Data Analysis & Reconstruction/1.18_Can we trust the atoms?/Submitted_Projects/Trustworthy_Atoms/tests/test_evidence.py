import numpy as np
import pytest

from atoms_challenge.evidence import accepted_failures, cutoff_tie_bounds, paired_rows


def test_resampled_coverage_keeps_whole_scene_weights_and_partial_final_tie():
    scores = np.array([0.9, 0.8, 0.7])
    failed = np.array([0, 1, 0])
    weights = np.array([2, 2, 1])
    assert accepted_failures(scores, failed, weights, 0.6) == (1, 3)


def test_cutoff_ties_report_both_attainable_failure_counts():
    scores = np.array([0.9, 0.8, 0.8, 0.7])
    failed = np.array([1, 1, 0, 0])
    result = cutoff_tie_bounds(scores, failed, accepted=2)
    assert result["frames_tied_at_cutoff"] == 2
    assert (result["min_failures_at_tie"], result["max_failures_at_tie"]) == (1, 2)


@pytest.mark.parametrize(
    ("other", "error"),
    [
        ({"b": {"group_id": "g"}}, "identical image IDs"),
        ({"a": {"group_id": "other"}}, "scene groups"),
    ],
)
def test_incomparable_methods_cannot_be_submitted_for_paired_analysis(other, error):
    with pytest.raises(ValueError, match=error):
        paired_rows({"reference": {"a": {"group_id": "g"}}, "other": other})
