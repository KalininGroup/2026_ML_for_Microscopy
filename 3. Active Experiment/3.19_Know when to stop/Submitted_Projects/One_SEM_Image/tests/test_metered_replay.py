"""Verify the decisions a reader can reproduce from a checkout of the submission."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import scale_sentinel_live as replay
from common import PAPER, read_csv, read_json, table
from scale_scorecard import starter_trace

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

EXAMPLE = "AsCast_Detail_Nital"


@pytest.mark.parametrize(
    ("limit", "views", "issued"),
    [(0.3, ["bse_low"], 0), (0.6, ["bse_low", "se_low"], 1)],
)
def test_blind_acquisition(
    monkeypatch: pytest.MonkeyPatch,
    limit: float,
    views: list[str],
    issued: int,
) -> None:
    """The decision must neither inspect the reference mask nor exceed the budget."""
    image = replay.Dataset.image
    opened: list[str] = []

    def frame(data: replay.Dataset, roi: str, view: str) -> np.ndarray:
        """Record each purchase as the replay opens an image."""
        assert roi == EXAMPLE
        opened.append(view)
        return image(data, roi, view)

    def label(*_: object) -> None:
        """A blind run cannot ask for the correct answer."""
        pytest.fail("A ground-truth mask was requested before scoring")

    monkeypatch.setattr(replay.Dataset, "image", frame)
    monkeypatch.setattr(replay.Dataset, "label", label)
    (row,) = replay.run(("trained",), EXAMPLE, None, blind=True, budget_us=limit)
    assert opened == views
    assert row["issued"] == issued
    assert row["dwell_us_per_pixel"] == pytest.approx(limit)
    assert all(k not in row for k in ("reference", "iou", "wrong", "forced_error"))
    assert ("mask_sha256" in row) is bool(issued)


def test_trace_matches_all_fields(tmp_path: Path) -> None:
    """Require the exact report, interval and spending of every starter decision."""
    out = tmp_path / "trace"
    rows = replay.run(("trained",), "starter", out, blind=False)
    assert len(rows) == 12
    assert read_json(out / "report.json") == rows
    assert sum(row["purchased"] for row in rows) == 2
    assert all((out / row["mask_file"]).is_file() for row in rows)
    table(out / "cases.csv", starter_trace(rows))
    expected = read_csv(PAPER / "study/follow-up/starter-trace.csv")
    assert read_csv(out / "cases.csv") == expected


def test_minimum_exposure() -> None:
    """Fail before acquisition if even the first image is unaffordable."""
    with pytest.raises(ValueError, match="first BSE image"):
        replay.run(("trained",), EXAMPLE, None, blind=True, budget_us=0.1)
