"""Guard the starter's batch information boundary and exact equal-spend controls."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from batch import (
    ARM,
    CUES,
    DATA,
    HIGH,
    LOW,
    PREDICTIONS,
    Cached,
    Dataset,
    Log,
    Settings,
    Source,
    acquire,
    calibration,
    comparisons,
    fold_id,
    rank,
    sweep,
    train_gate,
)
from common import SAMPLES


def test_cuts_and_ties() -> None:
    """Break ties lexicographically in both directions. No cutoff means no cutoff tie."""
    values = {"e": 10.0, "c": 1.0, "b": 1.0, "a": 0.0}
    assert rank(values, Settings("risk", "keep", 2)) == ({"a", "b"}, True)
    assert rank(values, Settings("risk", "purchase", 2)) == ({"b", "e"}, True)
    assert rank(values, Settings("risk", "purchase", 0)) == (set(), False)
    assert rank(values, Settings("risk", "purchase", 4)) == (set(values), False)
    assert len(set(sweep())) == 72


@pytest.mark.parametrize(
    ("cue", "task", "n"), [("gain", "keep", 2), ("risk", "keep", 0), ("risk", "purchase", 5)]
)
def test_oracle_and_bad_counts(cue: str, task: str, n: int) -> None:
    """The measured benefit cannot serve as a score for a live decision."""
    with pytest.raises(ValueError, match=r"Unknown batch priority|Invalid field count"):
        Settings(cue, task, n)


@pytest.mark.parametrize("task", ["purchase", "keep"])
def test_acquisition_order(task: str) -> None:
    """With a real starter fold, a high view can be requested only after all four short ones."""
    ds = Dataset(DATA / "starter")
    _, train, test = next(iter(ds.folds()))
    pool = "compact"
    outer = fold_id({e["specimen"] for e in train})
    inner = {g: Cached(PREDICTIONS, ARM, pool, g) for g in outer}
    policy = train_gate(calibration(ds, train, inner.__getitem__), outer)
    source = Source(
        Cached(PREDICTIONS, ARM, pool, outer), (inner[outer[0]], inner[outer[1]]), policy, {}
    )
    calls: list[tuple[str, str]] = []

    class Guard(Dataset):
        def label(self, roi: str) -> None:
            """Fail if the ordering policy asks to see a tracing."""
            raise AssertionError(roi)

        def image(self, roi: str, view: str) -> Any:
            """Require all four low-dwell requests before the first upgrade."""
            assert view == (LOW if len(calls) < 4 else HIGH)
            calls.append((roi, view))
            return super().image(roi, view)

    for cue in CUES:
        calls.clear()
        record = Log()
        acquire(Guard(DATA / "starter"), test, source, Settings(cue, task, 2), record)
        assert len(set(calls)) == len(calls) == (6 if task == "purchase" else 4)
        assert sum(r["accepted"] for r in record.records) == (4 if task == "purchase" else 2)
        assert sum(r["cost_proxy"] for r in record.records) / 1024**2 == pytest.approx(
            4 * (5.4 if task == "purchase" else 0.4)
        )


def test_matched_enumeration() -> None:
    """At half budget only one of 216 placements upgrades the two right fields every time."""
    records = []
    for s, i, k in itertools.product(SAMPLES, range(4), (0, 4)):
        records.append(
            {
                "roi": f"{s}_{i}",
                "specimen": s,
                "policy": f"purchase_{k}_risk",
                "cutoff_tie": False,
                "error_pp": 6.0 * int((i < 2) == (k == 0)),
            }
        )
    metrics = [
        {
            "policy": code,
            "specimen": "macro",
            "mae_pp": 0,
            "wrong_stop_fraction_of_all": 0,
            "wrong": 0,
        }
        for code in ("purchase_2_risk", "keep_2_risk")
    ]
    for item in comparisons(records, metrics):
        assert item["placements"] == 216
        assert item["at_least_as_good"] == 1
        assert item["uniform_mae_pp"] == 3
        assert item["uniform_wrong"] == (6 if item["task"] == "purchase" else 3)
