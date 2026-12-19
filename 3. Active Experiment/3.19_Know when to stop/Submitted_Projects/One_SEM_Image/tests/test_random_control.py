"""Synthetic checks of matched placement and its three-specimen distribution."""

from __future__ import annotations

import json
import sys
from itertools import permutations, product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from random_control import Assignment, random_schedules, random_summary


def _costs() -> list[dict[str, float]]:
    """Make four equal-sized fields with two different SE dwell times."""
    return [
        {"bse_low": 0.3, "se_low": low, "bse_high": 10.0, "se_high": 10.0}
        for low in (0.3, 0.5, 0.1 + 0.2, 0.5)
    ]


def test_complete_sequences_keep_order_and_use_receiving_costs() -> None:
    """Only the two cheap fields can receive the ordered pair in this example."""
    pair = ("se_low", "bse_high")
    single = ("se_high",)
    original = (pair, single, (), ())
    assignments = random_schedules(_costs(), original)
    assert len(assignments) == 6
    assert set(assignments) == {
        (pair, single, (), ()),
        (pair, (), single, ()),
        (pair, (), (), single),
        (single, (), pair, ()),
        ((), single, pair, ()),
        ((), (), pair, single),
    }


def test_only_total_dwell_is_fixed() -> None:
    """An increase in one field can cancel a decrease in a second field."""
    first = ("se_low", "bse_high")
    second = ("bse_high", "se_low")
    assignments = random_schedules(_costs(), (first, second, (), ()))
    assert len(assignments) == len(set(assignments)) == 8
    assert (second, first, (), ()) in assignments
    assert (first, (), second, ()) not in assignments


def test_identical_high_upgrades_give_uniform_subset_support() -> None:
    """Two high BSE purchases give six distinct pairs, with no detector swaps."""
    high = ("bse_high",)
    assignments = random_schedules(_costs(), (high, high, (), ()))
    assert len(assignments) == len(set(assignments)) == 6
    assert all(row.count(high) == row.count(()) == 2 for row in assignments)


def test_only_identity_is_feasible() -> None:
    """No extras or a purchase at the only cheap field gives a point mass."""
    costs = _costs()
    costs[2]["se_low"] = 0.5
    for original in (((), (), (), ()), (("se_low",), (), (), ())):
        assert random_schedules(costs, original) == [original]


def test_all_mixed_dwell_schedule_groups() -> None:
    """Partition all 16⁴ schedules independently by multiset and low SE charges."""
    views = ("se_low", "bse_high", "se_high")
    choices = [seq for size in range(4) for seq in permutations(views, size)]
    groups: dict[tuple[Assignment, int], list[Assignment]] = {}
    for row in product(choices, repeat=4):
        # High-view charges are constant within a multiset.
        extra = sum("se_low" in row[i] for i in (1, 3))
        groups.setdefault((tuple(sorted(row)), extra), []).append(row)

    costs = _costs()
    for expected in groups.values():
        original = expected[-1]
        actual = random_schedules(costs, original)
        assert actual[0] == original
        assert sorted(actual) == sorted(expected)


@pytest.mark.parametrize("view", [("bse_low",), ("other",), ("se_low", "se_low")])
def test_extras_must_be_distinct_new_acquisitions(view: tuple[str, ...]) -> None:
    """A cached re-read cannot be charged a second time."""
    with pytest.raises(ValueError, match="view"):
        random_schedules(_costs(), (view, (), (), ()))


@pytest.mark.parametrize("bad", [0.0, -0.5, 0.31, float("nan"), float("inf")])
def test_reject_invalid_cost_even_at_an_alternative_recipient(bad: float) -> None:
    """Every candidate needs a valid cost in tenths of a microsecond."""
    costs = _costs()
    costs[3]["se_low"] = bad
    with pytest.raises(ValueError, match="dwell"):
        random_schedules(costs, (("se_low",), (), (), ()))


def test_fold_size_is_fixed() -> None:
    """Refuse omitted fields even when their schedules would be empty."""
    with pytest.raises(ValueError, match="four"):
        random_schedules(_costs()[:3], ((), (), (), ()))
    with pytest.raises(ValueError, match="four"):
        random_schedules(_costs(), ((), (), ()))


def test_macro_distribution_keeps_assignment_multiplicity_and_ties() -> None:
    """The six equiprobable macro errors are 1, 1, 2, 3, 3 and 4."""
    folds = [[0, 0, 3], [3, 9], [0]]
    result = random_summary(folds, adaptive=3)
    assert result["n_assignments"] == result["n_valid"] == 6
    assert result["n_null"] == 0
    assert result["mean"] == pytest.approx(14 / 6)
    assert result["min"] == result["p05"] == 1
    assert result["max"] == result["p95"] == 4
    assert result["n_tied"] == 2
    assert result["n_at_least_as_good"] == 5
    assert result["p_random_at_least_as_good"] == pytest.approx(5 / 6)
    higher = random_summary(folds, adaptive=3, higher_is_better=True)
    assert higher["p_random_at_least_as_good"] == 0.5


def test_percentiles_are_attainable_values() -> None:
    """The inverse empirical CDF picks ranks 2 and 23 out of 24."""
    result = random_summary([[3 * i for i in range(1, 25)], [0], [0]], adaptive=None)
    assert result["p05"] == 2
    assert result["p95"] == 23
    assert result["p_random_at_least_as_good"] is None


def test_identity_with_roundoff_still_counts_as_a_tie() -> None:
    """A different reduction order can change the last bit of the same mean."""
    result = random_summary([[0.1], [0.2], [0.3]], adaptive=(0.1 + 0.2 + 0.3) / 3)
    assert result["n_tied"] == result["n_assignments"] == 1
    assert result["p_random_at_least_as_good"] == 1


def test_nulls_count_whole_assignments_without_conditioning() -> None:
    """A missing fold invalidates its whole combination, even if others are defined."""
    result = random_summary([[1, None], [None, 0, 1], [2, 3]], adaptive=1)
    assert result["n_assignments"] == 12
    assert result["n_valid"] == 4
    assert result["n_null"] == 8
    for key in ("mean", "min", "max", "p05", "p95", "p_random_at_least_as_good"):
        assert result[key] is None
    empty = random_summary([[None], [0, 1], [3]], adaptive=None)
    assert empty["n_null"] == 2
    assert empty["n_valid"] == 0
    assert empty["mean"] is None
    json.dumps([result, empty], allow_nan=False)


def test_require_three_nonempty_folds_with_finite_scores_or_none() -> None:
    """A missing assignment list or corrupt score is distinct from abstention."""
    with pytest.raises(ValueError, match="three"):
        random_summary([[1], [2]], adaptive=1)
    with pytest.raises(ValueError, match="nonempty"):
        random_summary([[1], [], [2]], adaptive=1)
    with pytest.raises(ValueError, match="finite"):
        random_summary([[None], [float("nan")], [2]], adaptive=None)
    with pytest.raises(ValueError, match="finite"):
        random_summary([[1], [2], [3]], adaptive=float("inf"))
