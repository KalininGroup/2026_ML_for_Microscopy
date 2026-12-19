import pytest

from atoms_challenge.wei_confidence import error_at_threshold, fit, held_out_scores, score, select_threshold


def training_rows():
    return [
        {"image_id": str(i), "group_id": str(i), "family": str(i),
         "features": [i / 9], "f1": .5 if i < 5 else .9, "has_predictions": True}
        for i in range(10)
    ]


def test_binary_score_increases_with_success_and_is_bounded():
    model = fit(training_rows())
    assert 0 < score([0], model) < score([1], model) < 1


def test_material_and_reference_group_labels_are_excluded():
    rows = training_rows()
    rows[1]["group_id"] = rows[0]["group_id"]
    before = held_out_scores(rows)["0"]
    rows[0]["f1"] = rows[1]["f1"] = 1.
    assert held_out_scores(rows)["0"] == pytest.approx(before)


def test_empirical_threshold_requires_support_and_abstains_when_none_qualifies():
    good = [{"score": .8, "f1": .9} for _ in range(16)]
    bad = [{"score": .7, "f1": .6} for _ in range(6)]
    assert select_threshold(good + bad) == .75
    assert error_at_threshold(good + bad, .75)["accepted"] == 16
    assert select_threshold(good[:3]) is None
