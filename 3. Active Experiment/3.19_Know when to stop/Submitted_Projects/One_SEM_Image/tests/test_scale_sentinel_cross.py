"""Verify the exact exchange distribution under both interpretations of a fixed warning."""

from __future__ import annotations

import itertools
from collections import Counter

import pytest
import scale_sentinel_cross as cross


@pytest.mark.parametrize("n", range(8))
def test_distribution(n: int) -> None:
    """Independent enumeration keeps ties and fixed invoices as distinct events."""
    groups = [[0, 0], [1], [2, 1], [0, 2], [1, 1], [2], [2, 0]][:n]
    independent = Counter(sum(g) for g in itertools.product(*groups))
    assert cross.hist(groups) == independent


@pytest.mark.parametrize("cause", ["conflict", "empty", "full"])
def test_swap(cause: str) -> None:
    """An endpoint purchase cannot move during the incremental-alarm check."""
    choose = {"reason": cause, "purchased": "1"}
    stop = {"reason": "interior", "purchased": "0"}
    for x, y in ((choose, stop), (stop, choose)):
        assert cross.support(x, y, fixed=False) == [(1, 0), (0, 1)]
        keep = cross.support(x, y, fixed=True)
        if cause == "conflict":
            assert len(keep) == 2
        else:
            assert keep == [(int(x["purchased"]), int(y["purchased"]))]
    assert cross.support(choose, choose, fixed=False) == [(1, 1)]
    assert cross.support(stop, stop, fixed=False) == [(0, 0)]


def test_hold_fields_equal() -> None:
    """Uneven instrument counts leave each traced region equally weighted."""
    inputs: list[tuple[cross.Row, cross.Row]] = []
    index = {}
    for i, roi in enumerate(("a", "b", "b")):
        data = {
            "roi": roi,
            "sem": str(i),
            "views": {"se_low": {"dwell_s": 0.5e-6}, "bse_low": {"dwell_s": 0.5e-6}},
        }
        x, y = str(i) + "L", str(i) + "H"
        inputs.append(({**data, "identifier": x}, {**data, "identifier": y}))
        for case in (x, y):
            initial = case == x
            index[case, "sentinel"] = {
                "purchased": int(initial),
                "reason": "conflict" if initial else "interior",
                "paid_us": "1" if initial else "0.5",
            }
            index[case, "first"] = {
                "miss": int(initial),
                "error": (40 if roi == "a" else 10) if initial else 0,
                "paid_us": "0.5",
            }
            index[case, "always"] = {"miss": 0, "error": 0, "paid_us": "1"}
    row, counts = cross.compare(inputs, index, fixed=True)
    assert row["observed_miss"] == 0
    assert row["high_miss"] == 3
    assert row["uniform_miss"] == 1.5
    assert row["uniform_mae"] == 6.25
    assert counts == {0: 1, 1: 3, 2: 3, 3: 1}
    inputs[0][0]["views"] = {**inputs[0][0]["views"], "se_low": {"dwell_s": 0.3e-6}}
    with pytest.raises(ValueError, match="Different condition"):
        cross.compare(inputs, index, fixed=False)


def test_settings_control() -> None:
    """Compare exact-count purchases at the same voltage and at the same field."""
    panels: list[tuple[cross.Row, cross.Row]] = []
    paid: cross.Lookup = {}
    for i in range(3):
        pair = []
        for setting in (5000, 20000):
            k = str(i) + "-" + str(setting)
            pair.append(
                {"identifier": k, "roi": str(i), "specimen": "s", "sem": "m", "voltage": setting}
            )
            for rule in ("endpoint", "sentinel", "first", "always"):
                purchase = rule == "always" or (
                    rule in ("sentinel", "endpoint") and i == 0 and setting == 5000
                )
                hit = not purchase and setting == 5000 and i == 0
                paid[k, rule] = {
                    "purchased": str(int(purchase)),
                    "paid_us": "0.8" if purchase else "0.4",
                    "miss": str(int(hit)),
                    "roi": str(i),
                    "error": str(12 if hit else 0),
                }
        panels.append((pair[0], pair[1]))
    a, freq = cross.condition_on_setting(panels, paid, fixed=True)
    assert a["movable"] == 0
    assert freq == {0: 1}
    b, freq = cross.condition_on_setting(panels, paid, fixed=False)
    assert b["movable"] == 1
    assert freq == {0: 1, 1: 2}
    assert b["uniform_mae"] == pytest.approx(4 / 3)
