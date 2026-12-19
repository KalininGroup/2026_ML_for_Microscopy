"""Reconstruct an exposure-matched change in the long BSE training slot."""

from __future__ import annotations

import itertools
import math
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
from common import DATA, PAPER, read_csv, read_json, require, samples, sha, training_rows
from scale_receipts import redraw

if TYPE_CHECKING:
    from pathlib import Path

BASE = PAPER / "runs/scale-v1"
ROOT = PAPER / "runs/scale-slots-v1"

POOLS = {"swap5": 5000, "swap20": 20000}
SIDES = (256, 512)
FOLDS = ("01", "02", "12")
SEEDS = (1701, 1702, 1703)
SOURCE = "Helios NanoLab"

Row = dict[str, Any]
Record = dict[str, str]
Cell = tuple[int, str, str, int]


def cells() -> list[Cell]:
    """Alternate the two replacements within each paired fold and initialisation."""
    return [
        (side, pool, fold, seed)
        for side, fold, seed, pool in itertools.product(SIDES, FOLDS, SEEDS, POOLS)
    ]


def _check_match(first: Record, other: Record) -> None:
    """A slot exchange retains physical field, detector, duration and nominal dwell."""
    keys = ("stack", "sample", "kind", "etch", "roi", "sem", "detector", "dwell", "mask_sha256")
    require(
        all(other[k] == first[k] for k in keys)
        and Decimal(first["dwell_s"]) == Decimal(other["dwell_s"]) == Decimal("0.00001")
        and int(other["compact"]) == 0
        and other["image_id"] != first["image_id"]
        and other["row"] != first["row"],
        "Training slot mismatch",
    )


def replace(inventory: list[Record], fold: str, pool: str) -> list[Record]:
    """Replace only the long BSE in each training field while preserving the original row order."""
    require(pool in POOLS and fold in FOLDS, "Unsupported arm or fold")
    available = [r for r in inventory if r["sample"] in samples(fold) and r["sem"] == SOURCE]
    original = training_rows(available, fold, "compact")
    roles = set(itertools.product(("SE", "BSE"), ("high", "low")))
    require(
        all(int(r["voltage"]) == 10000 for r in original)
        and all(
            {(r["detector"], r["dwell"]) for r in original if r["stack"] == stack} == roles
            for stack in {r["stack"] for r in original}
        ),
        "Unrecognised reference panel",
    )
    out = []
    for r in original:
        if (r["detector"], r["dwell"]) != ("BSE", "high"):
            out.append(r)
            continue
        options = [
            a
            for a in available
            if a["stack"] == r["stack"]
            and int(a["voltage"]) == POOLS[pool]
            and a["detector"] == "BSE"
            and a["dwell"] == "high"
        ]
        require(len(options) == 1, "Missing or ambiguous replacement")
        _check_match(r, options[0])
        out.append(options[0])
    require(
        len({r["image_id"] for r in out}) == len({r["row"] for r in out}) == 32
        and sum(int(r["compact"]) for r in out) == 24,
        "Duplicate acquisition or wrong slots",
    )
    return out


def assignment(inventory: list[Record], pool: str, fold: str, base: list[Record]) -> list[Row]:
    """Describe all 32 positions and their original and substituted identifiers."""
    old = training_rows(base, fold, "compact")
    new = replace(inventory, fold, pool)
    require(
        [r["image_id"] for r in old]
        == [r["image_id"] for r in training_rows(inventory, fold, "compact")],
        "First library order differs from compact training",
    )
    return [
        {
            "pool": pool,
            "fold": fold,
            "slot": i,
            "sample": b["sample"],
            "field": b["roi"],
            "stack": b["stack"],
            "sem": b["sem"],
            "detector": b["detector"],
            "dwell": b["dwell"],
            "dwell_s": b["dwell_s"],
            "voltage": b["voltage"],
            "previous_id": a["image_id"],
            "image_id": b["image_id"],
            "row": b["row"],
            "extra": 1 - int(b["compact"]),
        }
        for i, (a, b) in enumerate(zip(old, new, strict=True))
    ]


def design(data: Path = DATA, base: Path = BASE) -> tuple[list[Record], list[Row]]:
    """Construct and independently pair both new training schedules with the saved controls."""
    rows = read_csv(data / "inventory.csv")
    require([int(r["row"]) for r in rows] == list(range(774)), "Lost row identity")
    old = read_csv(base / "data/inventory.csv")
    out = []
    for pool, fold in itertools.product(POOLS, FOLDS):
        selected = assignment(rows, pool, fold, old)
        ids = [r["image_id"] for r in training_rows(old, fold, "compact")]
        for side, seed in itertools.product(SIDES, SEEDS):
            parent = base / f"side{side}" / f"aloe_pair-compact-train{fold}-s{seed}"
            saved = read_json(parent / "complete.json")
            order = parent / "schedule.npy"
            require(
                [str(x) for x in saved["trial"]["train_ids"]] == ids
                and np.array_equal(
                    redraw([int(r["stack"]) for r in selected], seed),
                    np.load(order, allow_pickle=False),
                ),
                "Unpaired slot order or update schedule",
            )
        out.extend(selected)
    return rows, out


def directory(root: Path, cell: Cell) -> Path:
    """Locate a substituted fit."""
    side, pool, fold, seed = cell
    require(cell in cells(), "Unknown fit")
    return root / f"side{side}" / f"aloe_pair-{pool}-train{fold}-s{seed}"


def verify_receipt(
    root: Path, base: Path, cell: Cell, library: list[Row], pins: dict[str, str]
) -> Row:
    """Check trial identities, exact positional pairing and optimiser and exposure records."""
    folder = directory(root, cell)
    side, pool, fold, seed = cell
    original = base / f"side{side}" / f"aloe_pair-compact-train{fold}-s{seed}"
    first = read_json(original / "complete.json")
    record = read_json(folder / "complete.json")
    ids = [int(r["image_id"]) for r in library if (r["pool"], r["fold"]) == (pool, fold)]
    require(
        len(ids) == len(set(ids)) == 32
        and record["trial"]
        == {
            **first["trial"],
            "pool": pool,
            "pins": {**pins, "training_side": str(side)},
            "train_ids": ids,
        }
        and record["initial_lr"] == first["initial_lr"],
        "Training mismatch",
    )
    outputs = record["outputs"]
    order = outputs["schedule.npy"]
    require(
        set(outputs) == {"train.csv", "weights.safetensors", "schedule.npy"}
        and np.array_equal(np.load(folder / "schedule.npy"), np.load(original / "schedule.npy"))
        and record["peak_allocated"] > 0
        and record["fit_seconds"] > 0,
        "Corrupt or unmatched fit",
    )
    logs = read_csv(folder / "train.csv")
    require(
        [int(r["step"]) for r in logs] == list(range(1, 385))
        and all(math.isfinite(float(r[k])) for r in logs for k in ("loss", "grad_norm", "factor")),
        "Missing or non-finite updates",
    )
    return {
        "side": side,
        "pool": pool,
        "train": fold,
        "seed": seed,
        "images": 32,
        "pixels_per_update": 8 * side**2,
        "seconds": record["fit_seconds"],
        "peak_bytes": record["peak_allocated"],
        "device": record["device"],
        "schedule_sha256": order,
        "checkpoint_sha256": outputs["weights.safetensors"],
        "receipt_sha256": sha(folder / "complete.json"),
    }


def check(root: Path = ROOT, data: Path = DATA, base: Path = BASE) -> list[Row]:
    """Independently replay memberships and all 13,824 training updates on a CPU."""
    _, lib = design(data, base)
    pins = read_json(root / "design.json")
    require(
        read_csv(root / "library.csv") == [{k: str(v) for k, v in r.items()} for r in lib],
        "Library drift",
    )
    records = [verify_receipt(root, base, c, lib, pins) for c in cells()]
    require(
        len({r["checkpoint_sha256"] for r in records}) == len(records)
        and read_csv(root / "fits.csv") == [{k: str(v) for k, v in r.items()} for r in records]
        and read_json(root / "complete.json") == completion(root),
        "Training report drift",
    )
    return records


def completion(root: Path) -> Row:
    """Record the complete, reproducible training inventory."""
    return {
        "fits": len(cells()),
        "outputs": {f: sha(root / f) for f in ("design.json", "library.csv", "fits.csv")},
    }


if __name__ == "__main__":
    print(f"Verified {len(check())} substituted fits with paired updates and acquisition IDs")
