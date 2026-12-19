"""Synthetic tests of sequential decisions without loading images, models or labels."""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decision import TrainingRow, fit_policy

_COSTS = {"bse_low": 0.3, "se_low": 0.5, "bse_high": 10.0, "se_high": 10.0}


def _row(
    low: float = 0.30,
    *,
    se: float = 0.30,
    high: float = 0.30,
    se_high: float = 0.30,
    contrast: float = 0.5,
    truth: float = 0.20,
) -> TrainingRow:
    """Supply one artificial field with distinct soft and binary measurements."""
    return {
        "truth": truth,
        "views": {
            name: {
                "fraction": value,
                "soft": value - 0.01,
                "sd_pp": 0.5,
                "entropy": 0.3,
                "contrast": contrast,
                "sensitivity_pp": 2.0,
            }
            for name, value in zip(_COSTS, (low, se, high, se_high), strict=True)
        },
    }


def test_same_initial_risk_different_upgrade_value() -> None:
    """Match the error of low BSE but make high BSE helpful only in low contrast."""
    helps = _row(high=0.20, contrast=0.2)
    hurts = _row(high=0.40, contrast=0.8)
    policy = fit_policy([helps, hurts] * 4)
    for row, expected in ((helps, "bse_high"), (hurts, "abstain")):
        seen = {"bse_low": row["views"]["bse_low"]}
        result = policy.decide(seen, _COSTS, 10.0)
        assert result["risk_pp"] == pytest.approx(10)
        assert result["action"] == expected
        assert result["selected"] == "bse_low"
        assert result["fraction"] == 0.30
        assert set(seen) == {"bse_low"}


def test_reassess_after_cheap_view_and_retain_it_if_sufficient() -> None:
    """Two initially identical observations diverge only after low SE is revealed."""
    partial = _row(low=0.35, se=0.30, high=0.20, se_high=0.35)
    complete = _row(low=0.35, se=0.20, high=0.35, se_high=0.35)
    policy = fit_policy([partial, complete] * 4)
    for row, expected in ((partial, "bse_high"), (complete, "accept")):
        views = row["views"]
        seen = {"bse_low": views["bse_low"]}
        assert policy.decide(seen, _COSTS, 10.5)["action"] == "se_low"
        seen["se_low"] = views["se_low"]
        result = policy.decide(seen, _COSTS, 10.0)
        assert result["selected"] == "se_low"
        assert result["action"] == expected
        if expected == "bse_high":
            assert policy.decide(seen, _COSTS, 9.99)["action"] == "abstain"
            seen["bse_high"] = views["bse_high"]
            result = policy.decide(seen, _COSTS, 0)
            assert result["selected"] == "bse_high"
        assert result["action"] == "accept"
        assert result["fraction"] == 0.20


def test_single_large_rescue_does_not_pay_for_high_dwell() -> None:
    """A 10 pp rescue raises the mean above the price, leaving seven 0.1 pp gains."""
    rows = [_row(high=0.299)] * 7 + [_row(high=0.20)]
    seen = {"bse_low": rows[0]["views"]["bse_low"]}
    assert fit_policy(rows).decide(seen, _COSTS, 10)["action"] == "abstain"
    rows[-2] = _row(high=0.20)
    assert fit_policy(rows).decide(seen, _COSTS, 10)["action"] == "bse_high"


def test_three_distinct_purchases_can_use_the_full_budget() -> None:
    """Successive observations can justify both high views after cheap SE."""
    all_three = _row(low=0.40, se=0.28, high=0.227, se_high=0.20)
    two = _row(low=0.40, se=0.28, high=0.20, se_high=0.40)
    one = _row(low=0.40, se=0.20, high=0.40, se_high=0.40)
    policy = fit_policy([all_three] * 4 + [two, one] * 2)
    seen = {"bse_low": all_three["views"]["bse_low"]}
    remaining = 20.5
    for name in ("se_low", "bse_high", "se_high"):
        assert policy.decide(seen, _COSTS, remaining)["action"] == name
        seen[name] = all_three["views"][name]
        remaining -= _COSTS[name]
    assert remaining == 0
    result = policy.decide(seen, _COSTS, remaining)
    assert result["action"] == "accept"
    assert result["selected"] == "se_high"


def test_oracle_choice_cannot_be_used_to_price_a_purchase() -> None:
    """A hidden truth could pick the better mask, but observed inputs are identical."""
    rows = [_row(high=0.20, truth=t) for t in (0.20, 0.40)] * 4
    seen = {"bse_low": rows[0]["views"]["bse_low"]}
    assert fit_policy(rows).decide(seen, _COSTS, 20.5)["action"] == "abstain"


def test_new_view_can_be_discarded_after_purchase() -> None:
    """A useful purchase on average can leave the original mask preferable."""
    good, bad = _row(high=0.20), _row(high=0.50)
    policy = fit_policy([good, bad] * 4)
    seen = {"bse_low": bad["views"]["bse_low"]}
    assert policy.decide(seen, _COSTS, 10)["action"] == "bse_high"
    seen["bse_high"] = bad["views"]["bse_high"]
    result = policy.decide(seen, _COSTS, 0)
    assert result["selected"] == "bse_low"
    assert result["fraction"] == 0.30
    assert result["action"] == "abstain"


def test_one_step_rule_can_miss_complementary_views() -> None:
    """Low SE identifies the correct mask but has no immediate gain by itself."""
    rows = []
    for truth, contrast in ((0.20, 0.80), (0.30, 0.20)):
        row = _row(high=0.20, truth=truth)
        # Only SE contrast reveals which of the two BSE masks is correct.
        row["views"] = {
            **row["views"],
            "se_low": {**row["views"]["se_low"], "contrast": contrast},
        }
        rows.extend([row] * 4)
    policy = fit_policy(rows)
    for row in rows:
        low = {"bse_low": row["views"]["bse_low"]}
        assert policy.decide(low, _COSTS, 10.5)["action"] == "accept"
        both = {name: row["views"][name] for name in ("bse_low", "se_low", "bse_high")}
        assert policy.decide(both, _COSTS, 0)["fraction"] == row["truth"]


def test_agreement_does_not_protect_against_unseen_shared_bias() -> None:
    """Aligned views can all miss when training and test references differ."""
    views = _row()["views"]
    result = fit_policy([_row(truth=0.30)] * 8).decide(views, _COSTS, 0)
    assert result["action"] == "accept"
    assert result["risk_pp"] == pytest.approx(0)
    assert 100 * abs(float(result["fraction"]) - 0.20) == pytest.approx(10)
    assert fit_policy([_row()] * 8).decide(views, _COSTS, 0)["action"] == "abstain"


def test_tolerance_is_inclusive_and_abstention_changes_only_reporting() -> None:
    """A payable improvement can be worth buying even below the reporting threshold."""
    row = _row(low=0.25, se=0.20)
    seen = {"bse_low": row["views"]["bse_low"]}
    assert fit_policy([row] * 8).decide(seen, _COSTS, 0)["action"] == "accept"
    strict = fit_policy([row] * 8, tolerance_pp=4.9)
    assert strict.decide(seen, _COSTS, 0)["action"] == "abstain"
    assert strict.decide(seen, _COSTS, 0, allow_abstain=False)["action"] == "accept"
    assert strict.decide(seen, _COSTS, 0.5, allow_abstain=False)["action"] == "se_low"
    assert fit_policy([row] * 8, tolerance_pp=6).decide(seen, _COSTS, 0.5)["action"] == "se_low"


@pytest.mark.parametrize("dwell", [0.3, 0.5])
def test_all_states_obey_budget_and_reproduce_the_same_report(dwell: float) -> None:
    """All eight states are order independent, use acquired masks and respect costs."""
    row = _row(low=0.35, se=0.30, high=0.24, se_high=0.20)
    policy = fit_policy([row] * 8)
    costs = {**_COSTS, "se_low": dwell}
    for size in range(4):
        for extras in combinations(("se_low", "bse_high", "se_high"), size):
            seen = {name: row["views"][name] for name in ("bse_low", *extras)}
            terminal = policy.decide(dict(reversed(seen.items())), costs, 0)
            assert terminal["action"] in {"accept", "abstain"}
            assert terminal["selected"] in seen
            assert terminal["fraction"] == seen[str(terminal["selected"])]["fraction"]
            for budget in (0, dwell - 0.01, dwell, 9.99, 10, 10.5, 20.5):
                step = policy.decide(seen, costs, budget)
                for key in ("selected", "fraction", "risk_pp"):
                    assert step[key] == terminal[key]
                if step["action"] in {"accept", "abstain"}:
                    assert step["action"] == terminal["action"]
                else:
                    name = str(step["action"])
                    assert name not in seen
                    assert costs[name] <= budget
            if not extras:
                assert policy.decide(seen, costs, dwell)["action"] == "se_low"


def test_invalid_fold_or_observation_is_rejected() -> None:
    """Fail closed on a malformed training fold, invalid state or invalid spend."""
    with pytest.raises(ValueError, match="eight"):
        fit_policy([_row()] * 7)
    policy = fit_policy([_row()] * 8)
    with pytest.raises(ValueError, match="bse_low"):
        policy.decide({}, _COSTS, 0)
    with pytest.raises(ValueError, match="budget"):
        policy.decide(_row()["views"], _COSTS, float("nan"))
    with pytest.raises(ValueError, match="fraction"):
        policy.decide(_row(low=1.1)["views"], _COSTS, 0)
