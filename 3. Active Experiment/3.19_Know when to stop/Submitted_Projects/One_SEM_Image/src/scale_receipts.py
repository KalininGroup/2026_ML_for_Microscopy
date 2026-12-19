"""Verify the compact fits offline from the 48 crops, schedules and receipts alone."""

from __future__ import annotations

import argparse
import itertools
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from common import FOLDS, PAPER, SAMPLES, check_files, read_csv, read_json, require, sha, table
from compact_data import build

RUN = PAPER / "runs/scale-v1"
SIDES = (128, 256, 512)
SEEDS = (1701, 1702, 1703)
Row = dict[str, Any]


def redraw(stacks: list[int], seed: int) -> np.ndarray:
    """Reconstruct a whole sequence specialised to four available images per field.

    All four images are used together at every visit. One generator chooses the
    sequence of fields and rotations. The other permutes the four image slots.
    """
    fields = sorted(set(stacks))
    available = {k: [j for j, v in enumerate(stacks) if v == k] for k in fields}
    require(
        len(fields) in {4, 8} and all(len(v) == 4 for v in available.values()),
        "Each field needs four distinct images",
    )
    a = np.random.Generator(np.random.PCG64(seed))
    b = np.random.Generator(np.random.PCG64(seed + 1))
    seq: list[list[int]] = []
    for _ in range(768 // len(fields)):
        a.shuffle(fields)
        for k in fields:
            slots = available[k].copy()
            b.shuffle(slots)
            seq.append([sorted(available).index(k), int(a.integers(8)), *slots])
    return np.array(seq, dtype=np.int64).reshape(384, 2, 6)


def members(inventory: list[Row], fold: str, training: list[Row]) -> list[Row]:
    """Cross-check the labelled crop inventory with a separately declared fold."""
    require(fold in FOLDS, "Unknown specimen split")
    allowed = {SAMPLES[int(code)] for code in fold}
    rows = [r for r in inventory if r["sample"] in allowed]
    assignments = [r for r in training if r["training_specimens"] == fold]
    ids = {int(r["image_id"]) for r in rows}
    require(
        len(ids) == len(rows) == len(assignments) == 16 * len(fold)
        and len({r["roi"] for r in rows}) == 4 * len(fold)
        and all(r["pool"] == "compact" and r["is_extra"] == "0" for r in assignments)
        and {(r["sample"], r["field"], int(r["image_id"])) for r in assignments}
        == {(r["sample"], r["roi"], int(r["image_id"])) for r in rows},
        "Wrong acquisition membership",
    )
    return rows


def verify_one(root: Path, entry: Row, rows: list[Row]) -> Row:
    """Recreate one minibatch sequence and check its source training record."""
    side, fold, seed = int(entry["side"]), entry["train"], int(entry["seed"])
    folder = root / f"side{side}" / f"aloe_pair-compact-train{fold}-s{seed}"
    record = read_json(folder / "complete.json")
    trial = record["trial"]
    require(
        trial["pins"]["training_side"] == str(side)
        and (trial["arm"], trial["pool"], trial["fold"], trial["seed"])
        == ("aloe_pair", "compact", fold, seed)
        and trial["train_ids"] == [int(r["image_id"]) for r in rows]
        and trial["smoke_steps"] == 0
        and entry["checkpoint_sha256"] == record["outputs"]["weights.safetensors"]
        and int(entry["images"]) == len(rows)
        and int(entry["pixels_per_update"]) == 8 * side**2,
        "Changed receipt or training IDs",
    )
    order = folder / "schedule.npy"
    trace = folder / "train.csv"
    check_files(folder, record["outputs"], {order.name, trace.name})
    generated = redraw([int(r["stack"]) for r in rows], seed)
    require(np.array_equal(generated, np.load(order, allow_pickle=False)), "Different schedule")
    history = read_csv(trace)
    uses = np.bincount(generated[:, :, 2:].ravel(), minlength=len(rows))
    require(
        [int(r["step"]) for r in history] == list(range(1, 385))
        and all(
            math.isfinite(float(r[k])) for r in history for k in ("loss", "factor", "grad_norm")
        )
        and np.all(uses == 3072 // len(rows)),
        "Update count, losses or exposure frequency changed",
    )
    return {
        "side": side,
        "train": fold,
        "seed": seed,
        "images": len(rows),
        "tracings": len(rows) // 4,
        "steps": len(history),
        "uses_per_image": int(uses[0]),
        "schedule_sha256": sha(order),
    }


def run(out: Path, root: Path = RUN) -> None:
    """Rebuild the compact packet, verify every fit and export the audit result."""
    require(not out.exists(), "Use a fresh destination")
    require(read_json(root / "complete.json")["fits"] == 36, "Wrong fit count")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        data = Path(tmp) / "data"
        build(data)
        inventory = read_csv(data / "inventory.csv")
        training = read_csv(data / "train.csv")
        require(
            inventory == read_csv(root / "data/inventory.csv")
            and training == read_csv(root / "data/train.csv"),
            "Different starter assignments",
        )
    fits = read_csv(root / "fits.csv")
    expected = {
        (side, fold, s)
        for fold in FOLDS
        for side in (SIDES if len(fold) == 2 else (256,))
        for s in SEEDS
    }
    require(
        len({e["checkpoint_sha256"] for e in fits}) == len(fits) == 36
        and {(int(e["side"]), e["train"], int(e["seed"])) for e in fits} == expected,
        "Missing or duplicate fit",
    )
    audit = [verify_one(root, e, members(inventory, e["train"], training)) for e in fits]
    for fold, seed in itertools.product(FOLDS, SEEDS):
        matched = {r["schedule_sha256"] for r in audit if r["train"] == fold and r["seed"] == seed}
        require(len(matched) == 1, "The training schedule changed across resolutions")
    out.mkdir()
    table(out / "receipts.csv", audit)
    print(
        "Verified 48 crops, 12 masks, 36 fit records and",
        sum(r["steps"] for r in audit),
        "updates",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
