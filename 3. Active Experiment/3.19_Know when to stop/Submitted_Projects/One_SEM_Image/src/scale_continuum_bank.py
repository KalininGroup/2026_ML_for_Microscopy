"""Deposit the two original float32 probabilities only at changeable outer cells."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from common import PAPER, dump, read_json, require, sha
from scale_map import MapBank
from scale_weight import BANK, encode
from scale_weight_pick import check_bank

INVENTORY = PAPER / "study/scale-direct/inputs/inventory.json"
DEPOSIT = PAPER / "runs/scale-continuum-v1"


def deposit(source: Path, images: Path, out: Path) -> None:
    """Identify pixels on which the two detector masks differ.

    Args:
        source: Directory of the full 512-grid predictions, with one folder per fold.
        images: Array of all registered images, ordered as in the training inventory.
        out: New folder for the two probabilities at each disputed pixel.
    """
    require(not out.exists(), "Use a fresh destination for the probability pairs")
    rows, codes = check_bank(BANK)
    indices = {(r["case"], r["train"]): r["index"] for r in rows if r["train"] == r["fold"]}
    readings: dict[str, np.ndarray] = {}
    frames = np.load(images, mmap_mode="r", allow_pickle=False)
    maps = {fold: MapBank(source / fold, fold) for fold in ("01", "02", "12")}
    for entry in read_json(INVENTORY)["trials"]:
        case, fold = entry["identifier"], entry["fold"]
        b, s = (
            maps[fold].get(frames[entry["views"][view]["row"]], 512, 512).probability
            for view in ("bse_low", "se_low")
        )
        code = codes[indices[case, fold]]
        require(case not in readings and np.array_equal(encode(b, s), code), "Mismatched maps")
        moved = (b >= 0.5) != (s >= 0.5)
        readings[case] = np.column_stack((b[moved], s[moved]))
    require(len(readings) == len(indices) == 133, "Missing outer maps")
    out.mkdir(parents=True)
    file = out / "dispute.npz"
    np.savez_compressed(file, allow_pickle=False, **readings)
    result = {
        "bank": sha(BANK / "sealed.json"),
        "output": sha(file),
        "rows": len(readings),
        "masks": len(readings) * 101,
        "cells": sum(len(r) for r in readings.values()),
    }
    dump(out / "sealed.json", result)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--maps", type=Path, required=True)
    cli.add_argument("--images", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=DEPOSIT)
    args = cli.parse_args()
    deposit(args.maps, args.images, args.out)
