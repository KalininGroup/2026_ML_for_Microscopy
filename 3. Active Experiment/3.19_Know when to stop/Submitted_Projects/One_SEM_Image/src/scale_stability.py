"""Exact sensitivity of a fixed pair of measurement schedules to rescoring labels."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from common import require

# Predictions appear as foreground counts. A gap uses higher-error minus lower-error.
Term = tuple[int, int]
Composite = tuple[Term, ...]
Objective = dict[str, list[Composite]]


class Positions(NamedTuple):
    """Eligible indices ordered by dominance for one side of an exchange."""

    favoured: np.ndarray
    neither: np.ndarray
    both: np.ndarray
    adverse: np.ndarray


class Mix(NamedTuple):
    """Counts of the extreme pools, middle positions, and feasible both-positive range."""

    first: int
    last: int
    middle: int
    least: int
    most: int


class Witness(NamedTuple):
    """An overlap gap and one exchange count decomposition attaining it."""

    gap: Fraction
    exchanges: int
    common_add: int
    common_remove: int


@dataclass(frozen=True)
class Field:
    """Only original boundary positions and counts needed for the foreground IoU gap."""

    qa: int
    qb: int
    ta: int
    tb: int
    add: Positions
    remove: Positions

    def best(self, k: int) -> Witness:
        """Maximise IoU(A) minus IoU(B) at exactly k exchanges."""
        a = mix(self.add, k)
        r = mix(self.remove, k)

        # A-only additions and B-only removals dominate both middle choices. Each
        # remaining double-positive addition (removal) raises (lowers) both TPs by one.
        def candidate(x: int) -> Witness:
            """Construct a candidate tracing edit and its resulting overlap gap."""
            u = self.ta + a.first - r.last + x
            v = self.tb + a.last - r.first + x
            gap = Fraction(u, self.qa - u) - Fraction(v, self.qb - v)
            removed = max(r.least, a.least - x)
            return Witness(gap, k, removed + x, removed)

        return max(
            (candidate(x) for x in range(a.least - r.most, a.most - r.least + 1)),
            key=lambda w: w.gap,
        )


def field_minimum(
    truth: int, observations: list[Composite], size: int, cap: int
) -> tuple[Fraction, int]:
    """Minimise a mean of signed absolute-error contrasts at one shared reference count."""
    require(0 <= truth <= size and 0 <= cap <= size and observations, "Invalid field")
    lo, hi = max(0, truth - cap), min(size, truth + cap)
    points = {lo, hi, truth}
    for terms in observations:
        require(terms, "Empty observation")
        for a, b in terms:
            require(0 <= a <= size and 0 <= b <= size, "Count outside image")
            points.update(x for x in (a, b) if lo <= x <= hi)

    def cost(q: int) -> int:
        """Compare the two absolute errors at a common reference area."""
        return sum(abs(a - q) - abs(b - q) for terms in observations for a, b in terms)

    chosen = min(points, key=lambda x: (cost(x), abs(x - truth), x))
    return Fraction(cost(chosen), len(observations)), chosen


def hostile(
    counts: dict[str, int], groups: Objective, size: int, cap: int
) -> tuple[Fraction, dict[str, int]]:
    """Compute an exact equal-field contrast in original pixel units with adverse labels."""
    require(counts.keys() == groups.keys() and counts, "Different field sets")
    pairs = {key: field_minimum(value, groups[key], size, cap) for key, value in counts.items()}
    return sum((p[0] for p in pairs.values()), Fraction(0)) / len(pairs), {
        key: v[1] for key, v in pairs.items()
    }


def crossing(counts: dict[str, int], groups: Objective, size: int) -> int | None:
    """Find the smallest cap admitting a nonpositive aggregate by nested minimisation."""
    if hostile(counts, groups, size, size)[0] > 0:
        return None
    lo, hi = -1, size
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if hostile(counts, groups, size, mid)[0] <= 0:
            hi = mid
        else:
            lo = mid
    return hi


def close_label(q: int, twice_estimate: int, size: int, *, to_pass: bool) -> int | None:
    """Find the nearest integer label count that changes a miss into a pass or vice versa."""
    require(size > 0 and 0 <= twice_estimate <= 2 * size and 0 <= q <= size, "Invalid interval")
    # 10 * |2q - 2p| <= N is the inclusive five-point tolerance.
    lo = max(0, (10 * twice_estimate - size + 19) // 20)
    hi = min(size, (10 * twice_estimate + size) // 20)
    candidates = [
        t for t in (q, lo - 1, lo, hi, hi + 1) if 0 <= t <= size and (lo <= t <= hi) == to_pass
    ]
    return min(candidates, key=lambda x: (abs(x - q), x)) if candidates else None


def boundary(t: np.ndarray) -> np.ndarray:
    """Both endpoints of each unequal horizontal or vertical pair on the original tracing."""
    require(t.ndim == 2 and t.dtype == bool, "Expected a Boolean image")
    e = np.zeros_like(t)
    v = t[1:] != t[:-1]
    h = t[:, 1:] != t[:, :-1]
    e[1:] |= v
    e[:-1] |= v
    e[:, 1:] |= h
    e[:, :-1] |= h
    return e


def mix(p: Positions, k: int) -> Mix:
    """Maximise the dominant count, then minimise use of dominated positions."""
    require(0 <= k <= sum(len(x) for x in p), "Insufficient positions")
    first = min(k, len(p.favoured))
    middle = min(k - first, len(p.neither) + len(p.both))
    return Mix(
        first,
        k - first - middle,
        middle,
        max(0, middle - len(p.neither)),
        min(middle, len(p.both)),
    )


def pick(p: Positions, k: int, n_both: int) -> np.ndarray:
    """Construct a deterministic row-major witness from the four disjoint source pools."""
    m = mix(p, k)
    require(m.least <= n_both <= m.most, "Invalid overlap allocation")
    return np.concatenate(
        (
            p.favoured[: m.first],
            p.neither[: m.middle - n_both],
            p.both[:n_both],
            p.adverse[: m.last],
        )
    )


def field(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> Field:
    """Group each original boundary pixel by reference and two frozen mask labels."""
    require(a.dtype == b.dtype == bool and a.shape == b.shape == t.shape and t.any(), "Bad masks")
    e = boundary(t)

    def pools(pos: np.ndarray, left: np.ndarray, right: np.ndarray) -> Positions:
        """Group pixel positions by their effects on the competing predictions."""
        return Positions(
            np.flatnonzero(pos & left & ~right),
            np.flatnonzero(pos & ~left & ~right),
            np.flatnonzero(pos & left & right),
            np.flatnonzero(pos & ~left & right),
        )

    q = int(t.sum())
    return Field(
        q + int(a.sum()),
        q + int(b.sum()),
        int((t & a).sum()),
        int((t & b).sum()),
        pools(e & ~t, a, b),
        pools(e & t, b, a),
    )


def first_tie(
    fields: dict[str, Field], limit: int
) -> tuple[int | None, dict[str, Witness], list[Fraction]]:
    """Maximise each field separately up to the cap, stopping at the first possible tie."""
    require(fields and limit >= 0, "Invalid search")
    winners = {key: f.best(0) for key, f in fields.items()}
    gaps = []
    for k in range(limit + 1):
        for key, f in fields.items():
            if k <= min(sum(map(len, f.add)), sum(map(len, f.remove))):
                w = f.best(k)
                if w.gap > winners[key].gap:
                    winners[key] = w
        gap = sum((w.gap for w in winners.values()), Fraction(0)) / len(fields)
        gaps.append(gap)
        if gap >= 0:
            return k, winners, gaps
    return None, winners, gaps
