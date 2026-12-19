"""Training slot identities, adverse replacements and paired selection."""

from __future__ import annotations

import itertools
from decimal import Decimal
from typing import TYPE_CHECKING

import pytest
import scale_slots as sl
from common import DATA, read_csv, samples, training_rows

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def rows() -> list[sl.Record]:
    """Full metadata with no pixel or outcome data."""
    return read_csv(DATA / "inventory.csv")


def test_locked_slot_plan(tmp_path: Path) -> None:
    """Every fit has a unique path and the same base batch draw."""
    assert len({sl.directory(tmp_path, c) for c in sl.cells()}) == 36
    _, lib = sl.design()
    assert len(lib) == 192
    assert sum(r["extra"] for r in lib) == 48
    with pytest.raises(ValueError, match="Unknown fit"):
        sl.directory(tmp_path, (1024, "swap5", "12", 1701))


@pytest.mark.parametrize(("fold", "pool"), list(itertools.product(sl.FOLDS, sl.POOLS)))
def test_one_exact_replacement(rows: list[sl.Record], fold: str, pool: str) -> None:
    """Compare replacements by physical labels, independently of metadata position."""
    ref = training_rows(rows, fold, "compact")
    selected = sl.replace(rows, fold, pool)
    assert len(selected) == 32
    assert {r["sample"] for r in selected} == samples(fold)
    assert sum(Decimal(r["dwell_s"]) for r in selected) == sum(Decimal(r["dwell_s"]) for r in ref)
    for a, b in zip(ref, selected, strict=True):
        if a["detector"] == "BSE" and a["dwell"] == "high":
            assert a["image_id"] != b["image_id"]
            assert int(b["voltage"]) == sl.POOLS[pool]
            for k in ("stack", "sample", "roi", "sem", "dwell_s", "mask_sha256"):
                assert a[k] == b[k]
        else:
            assert a == b


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("voltage", "20000"),
        ("sem", "other"),
        ("sample", "other"),
        ("mask_sha256", "x"),
        ("dwell_s", "0.1"),
        ("kind", "else"),
    ],
)
def test_bad_slot(rows: list[sl.Record], key: str, value: str) -> None:
    """A missing or incompatible acquisition invalidates the intervention."""
    next(r for r in sl.replace(rows, "01", "swap5") if r["compact"] == "0")[key] = value
    with pytest.raises(ValueError, match=r"replacement|slot mismatch"):
        sl.replace(rows, "01", "swap5")


def test_duplicate_and_holdout(rows: list[sl.Record]) -> None:
    """An eligible duplicate fails closed. Removing a held-out specimen changes nothing."""
    selected = sl.replace(rows, "02", "swap20")
    subset = [r for r in rows if r["sample"] in samples("02")]
    assert sl.replace(subset, "02", "swap20") == selected
    extra = next(r for r in selected if int(r["voltage"]) == 20000)
    with pytest.raises(ValueError, match="ambiguous"):
        sl.replace([*rows, extra], "02", "swap20")


def test_slot_order(rows: list[sl.Record]) -> None:
    """A complete but shuffled inventory may not change batch position."""
    base = read_csv(sl.BASE / "data/inventory.csv")
    with pytest.raises(ValueError, match="order"):
        sl.assignment(list(reversed(rows)), "swap20", "12", base)
