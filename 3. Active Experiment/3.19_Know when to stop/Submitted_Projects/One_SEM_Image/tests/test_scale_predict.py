"""Prove the compact 48-image deployment never depends on full-archive row positions."""

from pathlib import Path
from typing import Any

import compact_data
import numpy as np
import pytest
import scale_predict as pipeline
from common import DATA, read_csv, read_json, table


def _inputs() -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Shuffle row order while retaining each field and acquisition ID."""
    entries: list[dict[str, str]] = []
    episodes: list[dict[str, Any]] = [{"standard": False}]
    for region in range(12):
        shots = {}
        for kind in pipeline.VIEWS:
            j = len(entries)
            det, cost = kind.split("_")
            entries.append(
                {
                    "roi": str(region),
                    "image_id": str(234 + j),
                    "row": str(47 - j),
                    "detector": det.upper(),
                    "dwell": cost,
                }
            )
            shots[kind] = {"row": 100 + j, "file_id": 234 + j}
        episodes.append({"roi": str(region), "views": shots, "standard": True})
    return entries[::-1], episodes


def test_prediction_without_segmentation_masks(tmp_path: Path) -> None:
    """Require the reference masks for training alone, even at the compact input check."""
    inventory = [r for r in read_csv(DATA / "inventory.csv") if r["compact"] == "1"]
    for i, row in enumerate(inventory):
        row["row"] = str(i)
    table(tmp_path / "inventory.csv", inventory)
    table(tmp_path / "train.csv", read_csv(DATA / "train.csv"))
    np.lib.format.open_memmap(
        tmp_path / "images.npy", mode="w+", dtype="uint8", shape=(48, 1024, 1024)
    )
    fields, images = pipeline.compact_frames(tmp_path, read_json(DATA / "episodes.json"))
    assert len(fields) == 12
    assert len(images) == 48
    assert not images.flags.writeable
    with pytest.raises(FileNotFoundError, match=r"masks\.npy"):
        compact_data.check(tmp_path)
    np.save(tmp_path / "masks.npy", np.zeros((1, 1, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="twelve binary"):
        compact_data.check(tmp_path)


def test_compact_row_order_is_independent() -> None:
    """Different file order, source row and training row can identify a single image."""
    inventory, episodes = _inputs()
    got = pipeline.compact_indices(inventory, episodes)
    assert len(got) == 12
    for new, old in zip(got, episodes[1:], strict=True):
        assert new["roi"] == old["roi"]
        for k, r in new["views"].items():
            o = old["views"][k]
            assert o["row"] >= 100
            assert r["file_id"] == o["file_id"]
            assert r["row"] == 147 - o["row"]


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("roi", "different", "Substituted"),
        ("dwell", "medium", "Substituted"),
        ("detector", "unknown", "Substituted"),
        ("image_id", "999", "Missing starter"),
        ("row", "99", "Repeated compact"),
    ],
)
def test_bad_compact_frame(key: str, value: str, reason: str) -> None:
    """Reject inconsistent identities even with a complete-looking set of 48 frames."""
    inventory, episodes = _inputs()
    inventory[0][key] = value
    with pytest.raises(ValueError, match=reason):
        pipeline.compact_indices(inventory, episodes)


def test_compact_cache_accepts_the_subset_after_remapping() -> None:
    """The compact index has twelve episodes after the full set has been filtered."""
    inventory, episodes = _inputs()
    full = episodes + [{"standard": False} for _ in range(120)]
    compact = pipeline.compact_indices(inventory, full)
    pipeline.validate_episodes(compact, starter_only=True)
    pipeline.validate_episodes(full, starter_only=False)
    for wrong, flag in ((compact, False), (full, True), (compact[:-1], True), (full[1:], False)):
        with pytest.raises(ValueError, match="Bad episode table"):
            pipeline.validate_episodes(wrong, starter_only=flag)


def test_compact_row_cannot_substitute_another_detector() -> None:
    """The correct region and image number cannot make BSE stand in for SE."""
    inventory, episodes = _inputs()
    inventory[-1]["detector"] = "SE" if inventory[-1]["detector"] == "BSE" else "BSE"
    with pytest.raises(ValueError, match="Substituted starter view"):
        pipeline.compact_indices(inventory, episodes)


def test_nonstarter_cannot_replace_starter() -> None:
    """No borrowing from the unpaired archive for a missing region."""
    inventory, episodes = _inputs()
    episodes[-1]["standard"] = False
    with pytest.raises(ValueError, match="Incomplete compact"):
        pipeline.compact_indices(inventory, episodes)
