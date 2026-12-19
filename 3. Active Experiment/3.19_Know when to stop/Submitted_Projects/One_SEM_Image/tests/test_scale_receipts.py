"""Independent schedule, duplicate-image and held-out specimen checks for the CPU kit."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scale_receipts as sr
from common import dump, sha, table


def example() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Two four-field specimens with four acquisitions per field."""
    inventory = [
        {"sample": name, "roi": f"field{i}", "stack": str(17 - i), "image_id": str(i * 4 + j)}
        for i in range(8)
        for name in [sr.SAMPLES[i // 4]]
        for j in range(4)
    ]
    rows = [
        {
            "pool": "compact",
            "training_specimens": "0",
            "sample": r["sample"],
            "field": r["roi"],
            "image_id": r["image_id"],
            "is_extra": "0",
        }
        for r in inventory[:16]
    ]
    return inventory, rows


def test_reconstruct_batches() -> None:
    """Every visit includes all four images from two separate fields."""
    for n in (4, 8):
        stacks = [11 + i for i in range(n) for _ in range(4)]
        seq = sr.redraw(stacks, 1701)
        assert seq.shape == (384, 2, 6)
        assert np.all(seq[:, 0, 0] != seq[:, 1, 0])
        assert set(seq[:, :, 1].ravel()) == set(range(8))
        assert np.all(np.sort(seq[:, :, 2:], axis=-1) == 4 * seq[:, :, :1] + np.arange(4))
        assert not np.array_equal(sr.redraw(stacks, 1702), seq)
    with pytest.raises(ValueError, match="four distinct"):
        sr.redraw([i // 4 for i in range(15)], 1701)


@pytest.mark.parametrize("defect", ["foreign", "repeat", "extra", "unknown"])
def test_split_failures(defect: str) -> None:
    """Reject silent replacement of an inner-fold member or a repeated view."""
    inv, tr = example()
    assert sr.members(inv, "0", tr) == inv[:16]
    if defect == "foreign":
        tr[1]["sample"] = sr.SAMPLES[1]
    if defect == "repeat":
        tr[1] = tr[2]
    if defect == "extra":
        tr[2]["is_extra"] = "1"
    with pytest.raises(ValueError, match=r"Unknown specimen|Wrong acquisition"):
        sr.members(inv, "3" if defect == "unknown" else "0", tr)


def test_matching_files_still_need_the_expected_draw(tmp_path: Path) -> None:
    """A substituted schedule must fail even when its checksums have been updated."""
    inv, tr = example()
    rows = sr.members(inv, "0", tr)
    path = tmp_path / "side256/aloe_pair-compact-train0-s1701"
    path.mkdir(parents=True)
    table(
        path / "train.csv",
        [{"step": i, "factor": 1, "loss": 1, "grad_norm": 1} for i in range(1, 385)],
    )
    for seed in (1701, 1702):
        np.save(path / "schedule.npy", sr.redraw([int(r["stack"]) for r in rows], seed))
        out = {n: sha(path / n) for n in ("schedule.npy", "train.csv")}
        out["weights.safetensors"] = "trained"
        dump(
            path / "complete.json",
            {
                "outputs": out,
                "trial": {
                    "pins": {"training_side": "256"},
                    "seed": 1701,
                    "pool": "compact",
                    "arm": "aloe_pair",
                    "smoke_steps": 0,
                    "fold": "0",
                    "train_ids": list(range(16)),
                },
            },
        )
        e = {
            "side": 256,
            "seed": 1701,
            "train": "0",
            "receipt_sha256": sha(path / "complete.json"),
            "schedule_sha256": out["schedule.npy"],
            "checkpoint_sha256": "trained",
            "images": 16,
            "pixels_per_update": 8 * 256**2,
        }
        if seed == 1701:
            assert sr.verify_one(tmp_path, e, rows)["uses_per_image"] == 192
            history = (path / "train.csv").read_bytes()
            (path / "train.csv").write_bytes(history.replace(b",1,1,1", b",1,2,1", 1))
            with pytest.raises(ValueError, match=r"train\.csv"):
                sr.verify_one(tmp_path, e, rows)
            (path / "train.csv").write_bytes(history)
        else:
            with pytest.raises(ValueError, match="Different schedule"):
                sr.verify_one(tmp_path, e, rows)
