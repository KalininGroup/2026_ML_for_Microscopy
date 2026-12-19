"""Synthetic tests for the crossed-reader decision and payment decomposition."""

from __future__ import annotations

import itertools
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest
import scale_square as sq
import scale_square_score as score
import scale_square_summary as ss

N = sq.CELLS
Row = dict[str, Any]
Corner = tuple[int, int, int, int]


class Example(sq.Ledger):
    """Provide known measurements while recording how many paid reads each policy makes."""

    def __init__(self, base: Corner, se: Corner) -> None:
        """Store the two separate exposures without a label."""
        self.event: list[str] = []
        self.data = {"low": base, "both": se}

    def count(self, episode: Row, reader: sq.Reader, action: str) -> int:
        """Return a scalar and audit each access."""
        del episode
        self.event.append(action)
        index = 2 * int(reader[0] == "swap20") + int(reader[1] == 512)
        return self.data[action][index]


def _episode(k: int = 0, fee: float = 5e-7) -> Row:
    """Build one priced acquisition for the four combinations of readers."""
    return {
        "identifier": str(k),
        "specimen": "X",
        "voltage": 5000,
        "sem": "scope",
        "roi": str(k),
        "views": {"bse_low": {"dwell_s": fee}, "se_low": {"dwell_s": fee}},
    }


def _outcomes(
    base: Corner,
    se: Corner,
    truth: int,
    k: int = 0,
) -> list[Row]:
    """Replay the competing actions on a fixed set of synthetic observations."""
    ledger = Example(base, se)
    e = _episode(k)
    orders = {
        (str(k), edge, mode): sq.play(ledger, e, edge, mode)
        for edge, mode in itertools.product(sq.EDGES, sq.ACTIONS)
    }
    records, checks = score.score_case(orders, e, truth)
    assert len(records) == 12
    assert len(checks) == 4
    return records


def test_false_agreement_and_charge() -> None:
    """A pair can agree on zero, or disagree even when perfectly centred on the reference."""
    all_zero: Corner = (0, 0, 0, 0)
    example = Example(all_zero, (N, N, N, N))
    record = sq.play(example, _episode(), "grid5", "conflict")
    assert record["issued"] == 1
    assert record["estimate_pp"] == 0
    assert record["bought"] == 0
    assert example.event == ["low", "low"]
    assert Decimal(record["dwell"]) == Decimal("0.5")
    assert record["passes256"] == record["passes512"] == 3
    example = Example((0, N, 0, N), (0, N, 0, N))
    report = sq.play(example, _episode(), "grid20", "conflict")
    assert report["estimate_pp"] == 50
    assert report["issued"] == 0
    assert example.event == ["low", "low", "both", "both"]
    assert Decimal(report["dwell"]) == 1
    assert report["passes256"] == report["passes512"] == 6


def test_integer_threshold_and_repeated_receipt() -> None:
    """Distance is compared in integer units and a non-trigger cannot request the future."""
    assert not sq.conflict((0, N // 10))
    assert sq.conflict((0, N // 10 + 1))
    with pytest.raises(ValueError, match="Impossible"):
        sq.conflict((-1, N))
    with pytest.raises(ValueError, match="Unknown"):
        sq.decide((1, 1), lambda: (1, 1), "oops")
    with pytest.raises(ValueError, match="Impossible"):
        sq.decide((0, N), lambda: (0, N + 1), "conflict")
    example = Example((N,) * 4, (0,) * 4)
    point = sq.play(example, _episode(), "library512", "always")
    assert point["passes512"] == 12
    assert point["passes256"] == 0
    assert point["final_a"] == 0


def test_exact_error_identity() -> None:
    """Compare the formula for all small squares, arbitrary truths and both pairings."""
    domain = (0, 1, N // 5, N // 2, N - 1, N)
    for a, b, c, d, t in itertools.product(domain, repeat=5):
        orig = ss.geometry((a, b), (c, d), t)
        crossed = ss.geometry((a, c), (b, d), t)
        assert orig["common"] == crossed["common"]
        for left, right, g in (((a, b), (c, d), orig), ((a, c), (b, d), crossed)):
            assert g["error"] == 100 * (abs(sum(left) / 2 - t) + abs(sum(right) / 2 - t)) / (2 * N)
            assert g["error"] == g["common"] + g["excess"]


def test_estimator_advantage_is_not_acquisition_advantage() -> None:
    """A perfect midpoint can waste every purchase on an unaltered conflicting pair."""
    values = (0, N, 0, N)
    rows = _outcomes(values, values, N // 2)
    _, axes, c = ss.aggregate(rows)
    grid = next(v for v in axes if v["axis"] == "grid" and v["rule"] == "conflict")
    assert grid["miss"] == 0
    assert grid["issued"] == 0
    assert grid["wrong_issued"] is None
    assert c["initial_difference"] == -50
    assert c["gain_difference"] == pytest.approx(-0.025)
    assert c["loss_difference"] == pytest.approx(-49.975)
    assert not any(c[k] for k in ("grid_justified", "grid_preferred", "library_justified"))


def test_same_bill_excludes_small_price_difference() -> None:
    """Two equal-count allocations can differ by less than a floating addition can retain."""
    inputs = [
        {"bought": int(k < 2), "extra": price}
        for k, price in enumerate(
            ("4.000000000000000", "0.300000000000000", "0.300000000000001", "4.000000000000000")
        )
    ]
    ways, p = ss.allocation(inputs)
    assert ways == 2
    assert p == [Fraction(1, 2), 1, 0, Fraction(1, 2)]


def test_exact_matched_price_all_small_cases() -> None:
    """Compare selected marginals with a separate binary-pattern enumeration."""
    for costs, flags in itertools.product(
        itertools.product((1, 2, 3), repeat=4), itertools.product((0, 1), repeat=4)
    ):
        rows = [{"bought": v, "extra": p} for v, p in zip(flags, costs, strict=True)]
        ways, marginals = ss.allocation(rows)
        allowed = [
            f
            for f in itertools.product((0, 1), repeat=4)
            if sum(f) == sum(flags)
            and sum(x * y for x, y in zip(costs, f, strict=True))
            == sum(x * y for x, y in zip(costs, flags, strict=True))
        ]
        assert ways == len(allowed)
        assert marginals == [Fraction(sum(x[i] for x in allowed), ways) for i in range(4)]


def test_signal_finds_repair_and_can_win_both_guards() -> None:
    """One of two cases needs help. Blindly buying again also damages the other case."""
    tgt = N // 2
    exact = (tgt, tgt, tgt, tgt)
    rows = _outcomes((0, N // 2, 0, N // 2), exact, tgt) + _outcomes(exact, (N, N, N, N), tgt, 1)
    edges, axes, compare = ss.aggregate(rows)
    assert compare["grid_preferred"] is False
    assert compare["grid_beats_uniform"]
    assert compare["grid_beats_fixed"]
    assert compare["grid_justified"]
    assert not compare["library_justified"]
    assert all(
        r["placements"] == 2
        for r in edges
        if r["edge"].startswith("grid") and r["rule"] == "conflict"
    )
    x = next(r for r in axes if r["axis"] == "grid" and r["rule"] == "conflict")
    assert (x["rescued"], x["miss"], x["uniform_miss"]) == (1, 0, 1)
    assert (x["error"], x["uniform_mae"], x["dwell"]) == (0, 18.75, 0.75)


def test_field_balancing_keeps_counts_and_currency_separate() -> None:
    """A repeated tracing changes raw counts without receiving a higher mean weight."""
    rows = []
    for i, area in enumerate((0, 0, N)):
        pred = (area, area, area, area)
        result = _outcomes(pred, pred, 0, i)
        for r in result:
            r["roi"] = str(int(i > 1))
        rows.extend(result)
    _, axes, _ = ss.aggregate(rows)
    assert all(x["error"] == 50 and x["miss"] == 1 and x["wrong_issued"] == 1 / 3 for x in axes)


def test_matched_failures_from_identical_totals() -> None:
    """The two sides of the square must contain exactly the same four predictions."""
    with pytest.raises(ValueError, match="Nonidentical"):
        score.corners(
            {
                ("p", edge, mode): {"final_a": 1, "final_b": int(edge != "library256")}
                for edge, mode in itertools.product(sq.EDGES, sq.ACTIONS)
            },
            "p",
        )


def test_changed_cost_rejected() -> None:
    """Reject an otherwise valid receipt if one exposure was omitted from the bill."""
    e = _episode()
    row = sq.play(Example((0, 0, 0, 0), (0, 0, 0, 0)), e, "library256", "always")
    with pytest.raises(ValueError, match="Inconsistent"):
        score.score_one({**row, "dwell": "0.5"}, e, 0, (0, 0), (0, 0), {})
