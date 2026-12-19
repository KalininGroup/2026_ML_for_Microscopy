"""Keep a batch purchase fixed while changing its prediction grid."""

from __future__ import annotations

from typing import Any

import pytest
from scale_long_readout import panel_means, performance, readout
from scale_map import CELLS

Row = dict[str, Any]


def experiment() -> tuple[list[Row], dict[tuple[str, str, int], Row], dict[str, Row]]:
    """One of two fields receives the long exposure on both grids."""
    group: list[Row] = []
    book: dict[tuple[str, str, int], Row] = {}
    ranks: dict[str, Row] = {}
    for i, key in enumerate(("A", "B")):
        group.append(
            {
                "identifier": key,
                "roi": key,
                "sem": "M",
                "specimen": "s",
                "voltage": 5,
                "views": {"bse_high": {"dwell_s": 1.0e-5}},
            }
        )
        ranks[key] = {"roi": key, "net": 2 - i}
        book[key, "buy1_net", 0] = {"requested": ["BSE", "long"] if i == 0 else ["BSE"]}
        for side in (256, 512):
            for seed in (0, 1701):
                for long in (0, 1):
                    name = f"{'long' if long else 'low'}_{side}"
                    book[key, name, seed] = {
                        "image_ids": [i] if not long else [i, 2 + i],
                        "cost_proxy": (0.5 + 10 * long) * CELLS,
                        "prediction_fraction": 0.4 + i * (side / 1024) * 0.2,
                        "error_pp": ((8, 3) if side == 256 else (1, 4))[long] + i,
                        "iou": 0.7,
                    }
    return group, book, ranks


def test_readout_and_training_seeds() -> None:
    """The ensemble preserves membership. Each individual seed ranks its own first images."""
    group, book, ranks = experiment()
    a, b = [readout(group, book, ranks, "net", 1, n, 0) for n in (256, 512)]
    assert [r["image_ids"] for r in a] == [r["image_ids"] for r in b] == ["0;2", "1"]
    assert a[0]["final_error_pp"] == 3
    assert b[0]["final_error_pp"] == 4
    assert a[0]["dwell_us"] == b[0]["dwell_us"] == 10.5
    own = readout(group, book, ranks, "net", 1, 512, 1701)
    assert [r["buy"] for r in own] == [False, True]
    ranks["A"]["net"] = 0
    with pytest.raises(ValueError, match="Changed purchase"):
        readout(group, book, ranks, "net", 1, 512, 0)


def test_weighted_panels() -> None:
    """Small panels have the same weight as complete panels in this secondary average."""
    rows = readout(*experiment(), "net", 1, 512, 0)
    stats = performance(rows, starter=True, match_kind=False)
    assert stats["worse"] == 1
    assert stats["no_misses"] == 2
    assert stats["uniform"] == 3
    assert stats["mae"] == 3
    assert stats["placements"] == 2
    assert stats["as_good"] == 2
    more = [*rows, *({**rows[1], "voltage": 10, "roi": key} for key in ("B", "C", "D"))]
    assert panel_means(more) == (2.5, 2.5)
