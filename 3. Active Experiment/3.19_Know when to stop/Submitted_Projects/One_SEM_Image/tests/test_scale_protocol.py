"""Cross-check the published challenge rows and same-price random exposure schedules."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

import pytest
from common import read_csv, read_json
from scale_protocol import STUDY, random_scores
from scale_scorecard import standard

PUBLISHED = {
    "fitted": (14.26, 20.06, 20.97, 19.48, 22.35, 50.90),
    "otsu": (14.26, 15.67, 14.41, 14.43, 15.09, 35.33),
}


@pytest.mark.parametrize("method", ["fitted", "otsu"])
def test_public_comparison(method: str) -> None:
    """Compare the default results with vendor/starter/docs/baseline-results.md."""
    records = read_csv(STUDY / f"starter-{method}/roi_results.csv")
    published = read_json(STUDY / f"starter-{method}/summary.json")
    assert (published["seed"], published["upgrade_fraction"], published["tolerance_pp"]) == (
        17,
        0.5,
        5,
    )
    policies = (
        "training_mean",
        "always_low",
        "always_high",
        "random_upgrade",
        "quality_gate",
        "quality_gate_abstain",
    )
    for policy, value in zip(policies, PUBLISHED[method], strict=True):
        rows = [r for r in records if r["policy"] == policy]
        score = standard(policy, rows)[-1]
        assert round(score["mae_pp"], 2) == value
        assert score["issued"] == (
            12 if not policy.endswith("abstain") else (1 if method == "fitted" else 4)
        )
        ref = published["policies"][policy]
        assert score["mean_us"] * 1024**2 == pytest.approx(ref["cost_proxy"])
        assert score["mae_pp"] == ref["mae_pp"]
        assert score["coverage"] == ref["coverage"]
        assert score["iou"] == ref["iou"]
        assert score["wrong_all"] == ref["wrong_stop_fraction_of_all"]
        assert score["macro_wrong_issued"] == ref["wrong_stop_fraction_of_accepted"]
    if method == "fitted":
        assert sum(r["low_sufficient"] for r in published["pilot_diagnostics"]) == 3
        assert sum(r["rescued_by_high"] for r in published["pilot_diagnostics"]) == 2


def test_identical_rand_draws_for_readers() -> None:
    """Verify all 200 long-image allocations against both released threshold schedules."""
    rows = random_scores(STUDY, STUDY)
    reference = read_csv(STUDY / "starter-budgets/assignments.csv")
    count = 0
    for row in rows:
        if row["specimen"] != "all" or row["detector"] != "bse_high":
            continue
        selected = row["bought"].split(";") if row["bought"] else []
        k = row["long_per_specimen"]
        assert row["mean_us"] == pytest.approx(0.4 + 2.5 * k)
        assert len(selected) == 3 * k
        paid = Counter(
            r["roi"]
            for r in reference
            if r["policy"] == "random_upgrade"
            and int(r["seed"]) == row["seed"]
            and int(r["upgrades"]) == k
            and "bse_high" in r["requested"]
        )
        assert paid == Counter(dict.fromkeys(selected, 2))
        count += 1
    assert count == 200


def test_short_se_draws_hold_the_price_per_specimen() -> None:
    """A seed must preserve the identity of the specimen and its incremental cost."""
    rows = random_scores(STUDY, STUDY)
    doses = {"AsCast": 1.9, "Q980_0h_WC": 1.6, "Q980_9h_AC": 1.9}
    for specimen, total in doses.items():
        scores = [r for r in rows if r["specimen"] == specimen and r["detector"] == "se_low"]
        assert len(scores) == 20
        assert all(4 * r["mean_us"] == pytest.approx(total) for r in scores)
    full = [r for r in rows if r["specimen"] == "all" and r["detector"] == "se_low"]
    assert len({r["bought"] for r in full}) == 2
    assert fmean(r["mae_pp"] for r in full) == pytest.approx(1.686, abs=0.0005)


def test_scorecard_uses_one_vote_per_specimen() -> None:
    """Reconstruct every aggregate from the three printed specimen rows."""
    data = read_csv(STUDY / "follow-up/official.csv")
    for label in {row["method"] for row in data}:
        rows = [r for r in data if r["method"] == label]
        (overall,) = [r for r in rows if r["specimen"] == "all"]
        folds = [r for r in rows if r["specimen"] != "all"]
        assert len(folds) == len({r["specimen"] for r in folds}) == 3
        for r in folds:
            assert int(r["attempts"]) == 4
            assert float(r["wrong_all"]) == pytest.approx(float(r["wrong"]) / 4)
            assert float(r["coverage"]) == pytest.approx(float(r["issued"]) / 4)
            if not float(r["issued"]):
                assert not any(r[k] for k in ("mae_pp", "iou", "macro_wrong_issued"))
        for key in ("mae_pp", "iou", "coverage", "wrong_all", "macro_wrong_issued", "cost_proxy"):
            available = [float(r[key]) for r in folds if r[key]]
            if available:
                assert float(overall[key]) == pytest.approx(fmean(available))
            else:
                assert overall[key] == ""
        total = sum(float(r["total_cost_proxy"]) for r in folds)
        assert total == pytest.approx(float(overall["total_cost_proxy"]))
        assert total == pytest.approx(float(overall["mean_us"]) * 1024**2 * 12)
