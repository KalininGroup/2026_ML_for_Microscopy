import json

import pytest

from atoms_challenge import operating_point


def view(group, score, f1):
    return {"group_id": group, "score": score, "f1": f1}


def test_any_failed_accepted_view_counts_as_one_scene_failure():
    rows = [
        view("a", 0.9, 0.95),
        view("a", 0.9, 0.79),
        view("a", 0.9, 0.70),
        view("b", 0.9, 0.99),
        view("b", 0.2, 0.10),
        view("c", 0.1, 0.60),
    ]
    counts = operating_point.operating_counts(rows, 0.8)
    assert (counts["accepted_views"], counts["failed_accepted_views"]) == (4, 2)
    assert (counts["accepted_scenes"], counts["failed_accepted_scenes"]) == (2, 1)


def test_tiny_validation_set_cannot_certify_even_a_perfect_sample():
    threshold, table = operating_point.fit_threshold([view("a", 0.99, 0.9), view("b", 0.99, 0.95)])
    assert threshold is None
    assert not any(row["eligible"] for row in table)
    counts = operating_point.operating_counts([view("c", 0.99, 0.99)], threshold)
    assert counts["accepted_views"] == 0
    assert counts["scene_failure_rate"] is None


def test_validation_rejects_bad_low_score_group_and_selects_first_eligible_rule():
    validation = [view(f"good-{i}", 0.91, 0.99) for i in range(90)]
    validation += [view(f"bad-{i}", 0.64, 0.7) for i in range(25)]
    threshold, table = operating_point.fit_threshold(validation)
    assert threshold == 0.65
    assert not next(row for row in table if row["threshold"] == 0.6)["eligible"]
    assert operating_point.upper_failure_bound(0, 90, 0.005) < 0.1
    assert operating_point.upper_failure_bound(90, 90, 0.05) == 1


def test_operating_point_rejects_scene_overlap():
    with pytest.raises(ValueError, match="overlapping source scenes"):
        operating_point.assess_threshold([view("scene", 0.6, 0.9)], [view("scene", 0.8, 0.6)], 0.7)


def test_policy_is_persisted_before_test_rows_are_read(monkeypatch, tmp_path):
    validation = [view(f"validation-{i}", 0.9, 0.95) for i in range(100)]
    test = [view("test-failure", 0.9, 0.1)]

    def split(_, __, name):
        if name == "validation":
            return validation
        policy = json.loads((tmp_path / "policy.json").read_text())
        assert policy["threshold"] == 0.5
        return test

    monkeypatch.setattr(operating_point, "score_split", split)
    monkeypatch.setattr(operating_point, "load_quality_model", lambda _: {})
    model_path = tmp_path / "model.json"
    model_path.write_text("{}")
    result = operating_point.run("dataset", model_path, tmp_path)
    assert result["failed_accepted_scenes"] == 1
    assert result["upper_scene_failure"] == 1


def test_unknown_cohort_or_wrong_model_always_requires_review():
    policy = {"threshold": 0.75, "cohort_id": "verified", "model_sha256": "expected"}
    assert operating_point.needs_review(0.99, policy)
    assert operating_point.needs_review(0.99, policy, cohort_id="other", model_sha256="expected")
    assert operating_point.needs_review(0.99, policy, cohort_id="verified", model_sha256="wrong")
    assert operating_point.needs_review(float("nan"), policy, cohort_id="verified", model_sha256="expected")
    assert not operating_point.needs_review(0.75, policy, cohort_id="verified", model_sha256="expected")
