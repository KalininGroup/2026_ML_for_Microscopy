"""Independent rational checks of closed-interval containment and tolerance ties."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
import scale_continuum as c


def exact(a: np.ndarray, share: Fraction) -> int:
    """Threshold by literal exact multiplication on the original bits."""
    return c.BLOCK * sum(
        Fraction(float(x)) * (1 - share) + Fraction(float(y)) * share >= Fraction(1, 2)
        for x, y in a
    )


@pytest.mark.parametrize("seed", [17, 33, 49])
def test_enclosure_at_all_switches(seed: int) -> None:
    """Test both sides, every exact switch and a grid that omits most switches."""
    values = np.random.default_rng(seed).random((48, 2), dtype=np.float32)
    values = values[(values[:, 0] < 0.5) != (values[:, 1] < 0.5)]
    values = np.vstack(
        (values, np.array([[0, 1], [1, 0], [0.5, 0], [1e-36, 0.5], [0.5, 1e-42]], np.float32))
    )
    model = c.Envelope.from_dispute(0, values)
    edges = np.linspace(0, c.D, 9, dtype=np.int64)
    lo, hi, p, q = c.ranges(edges, [model])
    for i, edge in enumerate(edges):
        assert p[0, i] <= exact(values, Fraction(int(edge), c.D)) <= q[0, i]
    for x, y in values:
        k = (Fraction(1, 2) - Fraction(float(x))) / (Fraction(float(y)) - Fraction(float(x)))
        for delta in [Fraction(0), Fraction(1, 10**33), -Fraction(1, 10**33)]:
            v = k + delta
            if 0 <= v <= 1:
                for i in range(len(edges) - 1):
                    if int(edges[i]) <= v * c.D <= int(edges[i + 1]):
                        assert lo[0, i] <= exact(values, v) <= hi[0, i]


def test_simultaneous_ties() -> None:
    """A closed-interval witness can occur at a single tied weight."""
    a = np.array([[0, 1], [1, 0]], np.float32)
    model = c.Envelope.from_dispute(3, a)
    low, high, p, q = c.ranges(np.array([0, c.D // 2, c.D], np.int64), [model])
    assert np.array_equal(p, q)
    assert p.tolist() == [[16, 20, 16]]
    assert low.tolist() == [[16, 16]]
    assert high.tolist() == [[20, 20]]


def test_interior_witness() -> None:
    """The optimum can be attained strictly between all the old integer weights."""
    n = 16000
    values = np.repeat(np.array([[0, 0.8], [1, 0.205]], np.float32), n, axis=0)
    model = c.Envelope.from_dispute(0, values)
    points = np.arange(101, dtype=np.int64) * (c.D // 100)
    anchors = c.ranges(points, [model])[2]
    truth = np.array([[8 * n]], dtype=np.int64)
    assert np.all((truth - anchors) * 20 > c.CELLS)
    edges, low, high = c.refine([model], truth, np.array([[1]], np.int64), anchors)
    assert len(edges) > 101
    assert (low.min(axis=2) == 0).all()
    assert (high.min(axis=2) == 0).all()
    assert 0.62 < edges[high[0, 0].argmin()] / c.D < 0.63


def test_invalid_partition_and_bad_cells() -> None:
    """A gap at either endpoint and a unanimous deposit are never accepted."""
    value = c.Envelope.from_dispute(0, np.empty((0, 2), np.float32))
    for x in ([0, 8, c.D - 1], [1, c.D], [0, 9, 9, c.D]):
        with pytest.raises(ValueError, match="Partition"):
            c.ranges(np.array(x, np.int64), [value])
    with pytest.raises(ValueError, match="Non-disputed"):
        c.Envelope.from_dispute(0, np.array([[0.25, 0.25]], np.float32))


def test_equal_fields_both_voltages() -> None:
    """One incomplete instrument set cannot downweight its field."""
    rows = [{"roi": r, "voltage": v} for v in (5000, 20000) for r in ("i", "j", "j")]
    assert c.units({"pairs": list(range(6))}, rows).tolist() == [[2, 1, 1, 2, 1, 1]]


def test_strict_five_and_weighting() -> None:
    """The closest integers either side of the five-point limit give different results."""
    d = c.CELLS // 20
    a = np.array([[d, d + 1], [d + 1, d]], np.int64)
    assert c.targets(a, np.array([[5, 2]]))[:2].tolist() == [[[1, 1]], [[2, 5]]]
