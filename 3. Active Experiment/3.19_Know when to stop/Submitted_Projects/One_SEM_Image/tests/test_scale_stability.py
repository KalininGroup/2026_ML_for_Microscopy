"""Independent enumeration of the tracing perturbations on tiny fields."""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest
from scale_rescore import mask_witness
from scale_stability import (
    Composite,
    Objective,
    boundary,
    close_label,
    crossing,
    field,
    field_minimum,
    first_tie,
    hostile,
    pick,
)


def _neighbours(t: np.ndarray) -> tuple[list[int], list[int]]:
    """List candidate additions and removals for the brute-force comparison."""
    add: list[int] = []
    remove: list[int] = []
    for (y, x), v in np.ndenumerate(t):
        ys, xs = t.shape
        near = [
            t[i, j]
            for i, j in [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]
            if 0 <= i < ys and 0 <= j < xs
        ]
        if any(v != u for u in near):
            (remove if v else add).append(y * xs + x)
    return add, remove


def _brute(t: np.ndarray, a: np.ndarray, b: np.ndarray, k: int) -> Fraction:
    """Enumerate the overlap differences attainable with the given edit budget."""
    add, remove = _neighbours(t)

    def score(i: tuple[int, ...], j: tuple[int, ...]) -> Fraction:
        """Apply a candidate edit and compare the two overlap scores."""
        z = t.copy()
        for h in i:
            z.flat[h] = True
        for h in j:
            z.flat[h] = False

        def iou(m: np.ndarray) -> Fraction:
            """Return the exact overlap with the edited mask."""
            return Fraction(int(np.count_nonzero(m & z)), int(np.count_nonzero(m | z)))

        return iou(a) - iou(b)

    return max(score(i, j) for i in combinations(add, k) for j in combinations(remove, k))


@pytest.mark.parametrize("shape", [(2, 3), (3, 3), (1, 8), (3, 4)])
def test_random_fields_match_full_enumeration(shape: tuple[int, int]) -> None:
    """Compare every feasible exact exchange size, then check every cumulative cap."""
    rng = np.random.default_rng(66)
    for _ in range(25):
        t, a, b = rng.random((3, *shape)) < 0.5
        t[0, 0] = True
        add, remove = _neighbours(t)
        assert sorted(add + remove) == np.flatnonzero(boundary(t)).tolist()
        f = field(t, a, b)
        brute = []
        for k in range(min(len(add), len(remove)) + 1):
            w = f.best(k)
            assert w.gap == _brute(t, a, b, k)
            brute.append(w.gap)
            u = pick(f.add, k, w.common_add)
            v = pick(f.remove, k, w.common_remove)
            assert w.gap == mask_witness(t, a, b, u, v)
        cap, entries, curve = first_tie({"a": f}, len(brute))
        expected = next((k for k, g in enumerate(brute) if g >= 0), None)
        assert cap == expected
        assert entries["a"].gap == curve[-1]
        assert curve == [max(brute[: k + 1]) for k in range(len(curve))]


def test_exchange_selection_includes_middle_choices() -> None:
    """Exhaust all nonempty 2x2 tracings and every pair of predictions."""
    masks = [np.array(bits, dtype=bool).reshape(2, 2) for bits in product([0, 1], repeat=4)]
    for t, a, b in product(masks[1:], masks, masks):
        p, n = _neighbours(t)
        f = field(t, a, b)
        for k in range(min(len(p), len(n)) + 1):
            assert f.best(k).gap == _brute(t, a, b, k)


def test_empty_or_mistyped_labels_refused() -> None:
    """Undefined IoU cannot be silently included in a mean."""
    t = np.zeros((3, 4), dtype=bool)
    with pytest.raises(ValueError, match="Bad masks"):
        field(t, t, t)
    with pytest.raises(ValueError, match="Expected a Boolean"):
        boundary(t.astype(float))


def test_unusable_positions_refused() -> None:
    """A repeated or non-boundary index cannot appear in the witness."""
    t = np.zeros((3, 4), dtype=bool)
    t[0, 0] = True
    with pytest.raises(ValueError, match="Invalid exchange"):
        mask_witness(t, t, t, np.array([11]), np.array([0]))
    with pytest.raises(ValueError, match="Invalid exchange"):
        mask_witness(t, t, t, np.array([1, 1]), np.array([0, 0]))
    with pytest.raises(ValueError, match="Insufficient positions"):
        field(t, t, t).best(2)


def test_shared_reference_per_field() -> None:
    """The paired contrast uses one measurement per field even with several settings."""
    counts = {"x": 4, "y": 1}
    cases: Objective = {"x": [((2, 6), (4, 7)), ((5, 4), (1, 5))], "y": [((4, 2), (4, 5))]}
    for cap in range(8):

        def cost(i: int, j: int) -> Fraction:
            """Measure loss under a shared tracing for repeated views of one field."""
            return Fraction(
                abs(2 - i)
                - abs(6 - i)
                + abs(4 - i)
                - abs(7 - i)
                + abs(5 - i)
                - abs(4 - i)
                + abs(1 - i)
                - abs(5 - i)
                + 2 * (abs(4 - j) - abs(2 - j) + abs(4 - j) - abs(5 - j)),
                4,
            )

        expected = min(
            cost(i, j)
            for i, j in product(range(8), repeat=2)
            if abs(i - 4) <= cap and abs(j - 1) <= cap
        )
        gap, w = hostile(counts, cases, 7, cap)
        assert gap == cost(w["x"], w["y"]) == expected


def test_adverse_breakpoints_exact() -> None:
    """Compare every noisy count and cap with integer enumeration."""
    for q, a, b in product(range(7), repeat=3):
        data: list[Composite] = [((a, b),), ((6 - b, a),)]
        gaps = []
        for cap in range(7):
            got, w = field_minimum(q, data, 6, cap)

            def value(t: int, first: int = a, second: int = b) -> Fraction:
                """Compute the exact change in error at one candidate area."""
                return Fraction(
                    abs(first - t) - abs(second - t) + abs(6 - second - t) - abs(first - t), 2
                )

            assert got == min(value(t) for t in range(7) if abs(t - q) <= cap) == value(w)
            gaps.append(got)
        expected = next((k for k, g in enumerate(gaps) if g <= 0), None)
        assert crossing({"r": q}, {"r": data}, 6) == expected


def test_extreme_reference_and_omissions() -> None:
    """The gain can remain positive until the most extreme admissible change."""
    data: list[Composite] = [((0, 3), (6, 3)), ((0, 2), (6, 4))]
    assert crossing({"r": 3}, {"r": data}, 6) == 3
    assert crossing({"r": 3}, {"r": [((3, 6),)]}, 6) == 0
    with pytest.raises(ValueError, match="Different field sets"):
        hostile({"r": 3}, {"other": data}, 6, 2)
    with pytest.raises(ValueError, match="Count outside image"):
        field_minimum(3, [((4, 7),)], 6, 1)


@pytest.mark.parametrize("size", [4, 10, 19, 20, 33])
def test_half_count_tolerance_endpoints(size: int) -> None:
    """Use exact half-pixel estimates and accept a tie at the five-point limit."""
    for q, p, passing in product(range(size + 1), range(2 * size + 1), (True, False)):
        possible = [t for t in range(size + 1) if (10 * abs(2 * t - p) <= size) == passing]
        expected = min(possible, key=lambda t: (abs(q - t), t)) if possible else None
        assert close_label(q, p, size, to_pass=passing) == expected
