"""Checks on pools, integer supports and paid placements with deliberately tied scores."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pytest
import scale_votes as v
from scale_centre import construct
from scale_map import Surface
from scale_votes import _evidence
from scale_votes_score import envelope, place, tie_bounds


def test_exact_mean() -> None:
    """The paid-mask constructor reproduces the pooled rule for disjoint and tied fields."""
    rng = np.random.default_rng(16)
    for _ in range(12):
        first = rng.integers(0, 4, (3, 3)) / 3
        last = rng.integers(0, 4, (6, 6)) / 3
        x = v.pooled(first, last, side=12)
        assert np.array_equal(x, construct(first, last)["pooled"])


def test_packet_roundtrip() -> None:
    """Recover every bit, reject short data and never accept trailing bytes."""
    a = np.zeros((1024, 1024), bool)
    hard = dict.fromkeys(v.HARD, a)
    select = np.zeros((2, 11, 1024, 1024), np.uint8)
    select[0, 2, 1, 1] = 1
    select[1, 10, 3, 7] = 2
    blob = v.encode(hard, select)
    back, chosen = v.decode(blob)
    assert np.array_equal(select, chosen)
    assert all(np.array_equal(back[k], a) for k in v.HARD)
    for broken in (blob[:-7], blob + b"x"):
        with pytest.raises(ValueError, match="Bad vote packet"):
            v.decode(broken)


def test_separate_pools() -> None:
    """Only agreed pixels enter the two equal quotas. No ranking sees a reference."""
    hard = {k: np.array([[0, 0, 1, 1], [0, 0, 1, 1]], bool) for k in v.HARD}
    hard[v.NAMES[1]][1, 0] = True
    hard["both"][0] = [1, 0, 1, 0]
    hard["se"][1] = [0, 0, 0, 0]
    grid = np.array([[0.4, 0.4, 0.7, 0.8], [0.9, 0.2, 0.6, 0.7]])
    scores = dict.fromkeys(v.SCORES, grid)
    ranks = v.alternatives(hard, scores)
    assert np.array_equal(ranks[0, 0], [[2, 2, 0, 0], [0, 0, 2, 0]])
    assert np.array_equal(ranks[1, 1], [[0, 0, 2, 0], [0, 0, 1, 2]])


def test_six_surfaces() -> None:
    """Confirm all first-frame comparisons are independent of the purchased readout."""
    rng = np.random.default_rng(31)

    def draw(n: int) -> Surface:
        """Create three fitted probability maps without any labels."""
        return Surface.from_outputs(rng.uniform(size=(3, n, n)).astype(np.float32), n)

    first = [draw(n) for n in v.SIDES]
    second = [draw(n) for n in v.SIDES]
    a, one = _evidence(first, second)
    b, two = _evidence(first, first)
    assert all(np.array_equal(one[k], two[k]) for k in v.SCORES)
    assert any(not np.array_equal(a[k], b[k]) for k in v.PAID)
    assert all(np.array_equal(a[k], b[k]) for k in v.NAMES)


def test_all_four_pixel_pairs() -> None:
    """Compare every support endpoint against exhaustive unconstrained relabellings."""
    masks = np.array(list(product((False, True), repeat=4)), bool)
    for i, a in enumerate(masks):
        for j, b in enumerate(masks):
            cost = (((a == b)[None, :]) & (masks != a)).sum(1)
            for k in range(5):
                paid = masks[(i * 3 + j + k) % 16]
                report = envelope([a, b], k, paid)
                assert report["pass_changes"] == min(cost[masks.sum(1) == k])
                assert report["same_amount_changes"] == min(cost[masks.sum(1) == paid.sum()])
                assert report["add"] + report["remove"] == np.count_nonzero((a == b) & (a != paid))


def test_closed_integer_band() -> None:
    """A count on the five point boundary is inside even without any disputed pixels."""
    a = np.zeros(40, bool)
    assert envelope([a], 2, a)["pass_changes"] == 0
    assert envelope([a], 3, a)["pass_changes"] == 1
    assert envelope([~a], 37, a)["pass_changes"] == 1


def test_cutoff_assignments() -> None:
    """Check all subset sums of a tied block against exact best, worst and mean counts."""
    codes = np.array([0, 2, 2, 2, 1, 2], np.uint8)
    for t in product((False, True), repeat=6):
        right = np.array(t, bool)
        for k in range(1, 6):
            report = tie_bounds(codes, right, k)
            counts = [
                int(right[4]) + sum(t[i] for i in pick)
                for pick in combinations((1, 2, 3, 5), k - 1)
            ]
            assert (report["worst"], report["best"]) == (min(counts), max(counts))
            assert report["expected"] == pytest.approx(np.mean(counts))
    with pytest.raises(ValueError, match="Invalid cutoff quota"):
        tie_bounds(codes, np.ones(6, bool), 0)


def test_pool_bounds() -> None:
    """An empty pool is fixed. A tied pooled case can have the correct amount anywhere."""
    flip = np.array([0, 1, 0, 1], bool)
    correct = np.array([0, 1, 1, 0], bool)
    choices = np.full((len(v.SCORES), 4), 2, np.uint8)
    empty, _ = place(np.zeros(4, bool), flip, correct, choices)
    full, _ = place(np.ones(4, bool), flip, correct, choices)
    assert empty["quota"] == empty["best"] == empty["movable"] == 0
    assert full["mean_rank"] == full["uniform"] == full["correct"] == 1
    assert full["best"] == full["ceiling"] == 2
