import numpy as np
import pytest

from atoms_challenge.failure_audit import CANDIDATES, choose, guarded_predictions, held_out_predictions, learn


def examples():
    return [
        {
            "image_id": str(index),
            "group_id": str(index),
            "family": str(index),
            "features": np.full(6, index / 4),
            "metrics": [
                {"f1": .9, "tp": 9, "fp": 1, "fn": 1, "matched_distance_sum_px": 0.}
                if n == 0 else
                {"f1": .5, "tp": 5, "fp": 5, "fn": 5, "matched_distance_sum_px": 0.}
                for n in range(len(CANDIDATES))
            ],
            "raw_refined": {"f1": .85},
        }
        for index in range(5)
    ]


def test_nested_selection_uses_a_baseline_when_no_candidate_improves():
    selected = guarded_predictions(examples())
    assert all(choice[0] == 0 for choice in selected)


def test_held_out_score_does_not_read_its_reference_labels():
    rows = examples()
    expected = held_out_predictions(rows)[0]
    rows[0]["metrics"] = [{"f1": 0.0} for _ in CANDIDATES]
    assert held_out_predictions(rows)[0] == pytest.approx(expected)


def test_review_score_is_bounded_and_missing_training_is_rejected():
    rows = examples()
    assert 0 <= choose(np.full(6, 9.0), learn(rows))[1] <= 1
    with pytest.raises(ValueError, match="development"):
        learn([])
