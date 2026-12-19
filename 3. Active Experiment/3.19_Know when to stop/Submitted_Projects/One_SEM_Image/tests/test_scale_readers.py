"""Independent checks for one-fit signals and disjoint network assignments."""

from __future__ import annotations

import itertools
from decimal import Decimal
from typing import Any

import numpy as np
import pytest
import scale_coupling as cp
import scale_readers as fit


def test_record_all_three_hard_choices() -> None:
    """Ensure exact ties are assigned foreground under all readouts."""
    data = np.random.default_rng(128).random((3, 8, 8), dtype=np.float32)
    data[:, 0, 0] = 0.5
    choice = fit.packed(data, 1 - data)
    bits = np.unpackbits(choice, axis=2).reshape(3, 3, 8, 8)
    np.testing.assert_array_equal(bits[:, 0], data >= 0.5)
    np.testing.assert_array_equal(bits[:, 2], data <= 0.5)
    assert bits[:, 1].all()


@pytest.mark.parametrize("bad", [np.nan, -0.001, 1.01])
def test_bad_input_rejected(bad: float) -> None:
    """Reject non-finite and out-of-range model probabilities."""
    data = np.ones((3, 8, 8), np.float32)
    data[2, 0, 0] = bad
    with pytest.raises(ValueError, match="Invalid"):
        fit.packed(data, data.copy())


def test_each_request_is_billed_once_and_with_the_correct_models() -> None:
    """Reproduce both paid decisions without using a tracing."""
    event: dict[str, Any] = {
        "identifier": "one",
        "specimen": "AsCast",
        "views": {
            "bse_low": {"file_id": 1, "dwell_s": 0.5e-6},
            "se_low": {"file_id": 2, "dwell_s": 0.3e-6},
        },
    }
    counts = {
        (side, s, reader): 100 * (s - 1700)
        for side, s, reader in itertools.product(fit.SIDES, fit.SEEDS, fit.READOUTS)
    }
    counts[512, 1703, "bse"] = 200000
    counts[256, 1702, "se"] = 150000
    decisions = fit.actions(event, counts)
    assert len(decisions) == 72
    for r in decisions:
        must_buy = r["rule"] in ("always", "extended") or (
            r["rule"] == "conflict" and r["seed512"] == 1703
        )
        assert r["purchased"] == int(must_buy)
        assert Decimal(r["paid_us"]) == (Decimal("0.8") if must_buy else Decimal("0.5"))
        for n in fit.SIDES:
            s = r["seed" + str(n)]
            assert r["final" + str(n)] == counts[n, s, r["terminal"] if must_buy else "bse"]


def test_warning_reverses_for_another_fitted_reader() -> None:
    """A warning can help its own fit and hurt the transferred fit."""
    x = {
        (0, 0): cp.Observation(1, 11, 0),
        (1, 1): cp.Observation(0, 0, 16),
        (2, 2): cp.Observation(0, 5, 5),
    }
    results = cp.contrast(x)
    assert results["own_hits"] == results["own_net"] == 2
    assert results["other_hits"] == 0
    assert results["other_net"] == -1
    assert results["own_gain_pp"] == pytest.approx(11 / 3)
    assert results["other_gain_pp"] == pytest.approx(-16 / 6)


@pytest.mark.parametrize("count", [3, 9])
def test_constant_warning_has_no_crossing_effect(count: int) -> None:
    """A policy that always buys must have the same gain after exchange."""
    paired = [(a, b) for a, b in fit.PAIRS if a == b or count == 9]
    x = {k: cp.Observation(1, 2 * i, 14 - i) for i, k in enumerate(paired)}
    row = cp.contrast(x)
    assert row["delta_hits"] == row["delta_net"] == 0
    assert row["delta_gain_pp"] == pytest.approx(0.0)


def test_full_pairing_matches_all_cyclic_reassignments() -> None:
    """Check the full graph by shifting a matrix in four directions."""
    pairs = [(i, j) for i in range(3) for j in range(3)]
    rng = np.random.default_rng(42)
    for _ in range(500):
        w, f, h = (rng.integers(0, 2, size=(3, 3)) for _ in range(3))
        data = {j: cp.Observation(int(w[j]), 6 * float(f[j]), 6 * float(h[j])) for j in pairs}
        values = cp.contrast(data)
        for column, target in (("hits", f), ("net", f - h)):
            own = 4 * int((w * target).sum())
            other = sum(
                int((w * np.roll(target, shift=(i, k), axis=(0, 1))).sum())
                for i, k in itertools.product((1, 2), repeat=2)
            )
            assert values["own_" + column] == own
            assert values["other_" + column] == other
            assert values["delta_" + column] == own - other


def test_irregular_graph_is_invalid() -> None:
    """Reject a reassignment that changes the frequency of a reader."""
    data = {j: cp.Observation(1, 8, 0) for j in ((0, 0), (0, 1), (3, 3))}
    with pytest.raises(ValueError, match="same weight"):
        cp.contrast(data)


def test_summary_keeps_event_counts_and_field_weights_distinct() -> None:
    """Count events by trial and average acquisition errors within fields."""
    rows = []
    for i, roi in enumerate(("a", "b", "b")):
        vals = {k: cp.Observation(1, 12 if i == 0 else 0, 1) for k in fit.PAIRS}
        rows.append({"roi": roi, "case": str(i), "price": 1.5, **cp.contrast(vals)})
    report = cp.summarize(rows)
    assert report["n"] == report["neither"] == report["buys"] == 3
    assert report["own_hits"] == report["other_hits"] == 1
    assert report["own_gain_pp"] == 5
    assert report["extra_us_per_pixel_total"] == 4.5
    with pytest.raises(ValueError, match="Mixed"):
        cp.summarize(rows + rows)
