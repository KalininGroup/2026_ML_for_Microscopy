import numpy as np
import pytest

from atoms_challenge.confidence_blind import mask_centroids
from atoms_challenge.confidence_transfer import bounded_fit, bounded_score, held_out
from test_wei_confidence import training_rows


def test_extreme_features_saturate_and_empty_predictions_abstain():
    rows = training_rows()
    model = bounded_fit(rows, (0,))
    assert bounded_score([100], model) == bounded_score([1e10], model)
    assert bounded_score([-1e10], model) < bounded_score([1e10], model)
    rows[0]["has_predictions"] = False
    assert held_out(rows, (0,))[0]["score"] == 0


def test_transferred_score_excludes_groups_shared_with_held_out_family():
    rows = training_rows()
    rows[1]["group_id"] = rows[0]["group_id"]
    before = held_out(rows, (0,))[0]["score"]
    rows[0]["f1"] = rows[1]["f1"] = 1.
    assert held_out(rows, (0,))[0]["score"] == pytest.approx(before)


def test_published_class_mapping_combines_species_and_uses_xy_centroids():
    classes = np.full((5, 6), 2)
    classes[1, 2:4] = 0
    classes[3, 4] = 1
    maps = np.eye(3)[classes]
    np.testing.assert_array_equal(mask_centroids(maps), [[2.5, 1], [4, 3]])
    maps[0, 0] = 0
    with pytest.raises(ValueError, match="probabilities"):
        mask_centroids(maps)
