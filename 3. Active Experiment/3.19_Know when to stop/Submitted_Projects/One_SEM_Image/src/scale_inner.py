"""Train the 512-pixel calibration models on one specimen at a time."""

from __future__ import annotations

import argparse
import gc
import itertools
import math
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import compact_data
import fit
import scale_fit as outer
import torch
import trials
from common import PAPER, dump, read_csv, read_json, require, sha, table
from scale_predict import check_counter
from scale_receipts import members, verify_one
from strict_quadrants import strict_area

SIDE = 512

Row = dict[str, Any]


def cells() -> list[tuple[str, int]]:
    """One single-specimen training set, four fields and 16 images per model."""
    return list(itertools.product(outer.SC["calibration_folds"], outer.SC["seeds"]))


def inputs() -> dict[str, str]:
    """Reuse the paired training recipe across calibration and evaluation."""
    return outer.inputs()


def partner(tables: list[Row], fold: str, seed: int) -> str:
    """Get the paired 256 run and disallow substitution of any other fit."""
    rows = [
        r
        for r in tables
        if r["train"] == fold and int(r["seed"]) == seed and int(r["side"]) == 256
    ]
    require(
        (fold, seed) in cells() and len(rows) == 1 and int(rows[0]["images"]) == 16,
        "Expected one paired calibration fit",
    )
    return str(rows[0]["schedule_sha256"])


def verify(root: Path, fold: str, seed: int, data: Path) -> Row:
    """Check all training memberships, weights, updates and numerical configuration."""
    directory = outer.trial_path(root, SIDE, fold, seed)
    done = directory / "complete.json"
    rec = read_json(done)
    archive = data.parent / "fits.csv"

    expected = partner(read_csv(archive), fold, seed)
    weights = directory / "weights.safetensors"
    require(
        rec["initial_lr"] == trials.CFG["optimizer"]
        and rec["trial"]["encoder_sha256"] == trials.CFG["initial"]["aloe"]["sha256"]
        and expected == rec["outputs"]["schedule.npy"]
        and check_counter(weights) == 384,
        "Training setup or schedule mismatch",
    )
    row = {
        "side": SIDE,
        "train": fold,
        "seed": seed,
        "images": 16,
        "pixels_per_update": 8 * SIDE**2,
        "seconds": rec["fit_seconds"],
        "peak_bytes": rec["peak_allocated"],
        "device": rec["device"],
        "schedule_sha256": expected,
        "checkpoint_sha256": sha(weights),
        "receipt_sha256": sha(done),
    }
    selected = members(read_csv(data / "inventory.csv"), fold, read_csv(data / "train.csv"))
    verify_one(root, row, selected)
    return row


def verify_all(root: Path, data: Path) -> list[Row]:
    """Require the nine verified fits before any new inference."""
    compact_data.check(data)
    rows = [verify(root, fold, seed, data) for fold, seed in cells()]
    require(len({r["checkpoint_sha256"] for r in rows}) == 9, "Duplicate weights")
    return rows


def execute(args: argparse.Namespace) -> None:
    """Pair each calibration fit with its 256-pixel training schedule.

    Args:
        args: Completed outer run, encoder weights, output directory and training options.

    Raises:
        ValueError: The training pairs, configuration or GPU settings are inconsistent.
        TimeoutError: The time budget expires between fits.
    """
    root = args.out
    pins = inputs()
    start = time.monotonic()
    data = args.outer / "data"
    compact_data.check(data)
    inventory = read_csv(data / "inventory.csv")
    design = read_json(args.outer / "design.json")
    require(all(design.get(k) == v for k, v in pins.items()), "Incompatible base run")
    fits = read_csv(args.outer / "fits.csv")
    for fold, seed in cells():
        partner(fits, fold, seed)
    if args.check:
        print("Found all nine matching 256-pixel calibration fits.", flush=True)
        return
    require(
        math.isfinite(args.max_seconds)
        and args.max_seconds > 0
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and torch.cuda.is_available(),
        "Expected one deterministic CUDA device and a positive time budget",
    )
    if args.resume:
        require(read_json(root / "design.json") == pins, "Different study on resume")
    else:
        root.mkdir(parents=True)
        dump(root / "design.json", pins)
    dest = root / f"side{SIDE}"
    dest.mkdir(exist_ok=True)
    opt = argparse.Namespace(
        data=data,
        weights=args.weights,
        smoke_steps=0,
        reserve_gib=12,
        resume=args.resume,
        out=dest,
    )
    cfg = deepcopy(trials.CFG)
    cfg["inputs"]["side"] = SIDE
    torch.use_deterministic_algorithms(mode=True)
    for i, (fold, seed) in enumerate(cells(), start=1):
        if time.monotonic() - start > args.max_seconds:
            raise TimeoutError("Time cap at fit boundary, resume verified fits with --resume")
        print(f"Starting {i}/9 on specimen {fold}, seed {seed}", flush=True)
        with (
            patch.object(fit, "area_loss", strict_area),
            patch.object(fit, "train", outer._train_recomputed),  # noqa: SLF001
        ):
            fit.run_trial(
                opt,
                "aloe_pair",
                "compact",
                fold,
                seed,
                {**pins, "training_side": str(SIDE)},
                cfg,
                inventory,
            )
        row = verify(root, fold, seed, data)
        print(f"Verified fit {i} in {row['seconds']:.1f} seconds", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    rows = verify_all(root, data)
    done = root / "complete.json"
    files = ("design.json", "fits.csv")
    if not done.exists():
        table(root / "fits.csv", rows)
        dump(done, {"fits": 9, "outputs": {k: sha(root / k) for k in files}})
    require(
        read_json(done) == {"fits": 9, "outputs": {k: sha(root / k) for k in files}}
        and read_csv(root / "fits.csv") == [{k: str(v) for k, v in r.items()} for r in rows],
        "Changed receipt",
    )
    print("All nine calibration fits verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PAPER / "work/inner")
    parser.add_argument("--outer", type=Path, default=PAPER / "work/scale")
    parser.add_argument("--weights", type=Path, default=PAPER / "weights")
    parser.add_argument("--max-seconds", type=float, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check fit pairings without training")
    execute(parser.parse_args())
