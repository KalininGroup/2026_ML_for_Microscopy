"""Train two balanced long-BSE replacements using the original paired training function."""

from __future__ import annotations

import argparse
import gc
import math
import os
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import compact_data
import fit
import numpy as np
import scale_fit as outer
import scale_slots as slots
import torch
import trials
from common import DATA, PAPER, dump, read_csv, read_json, require, sha, table
from scale_predict import check_counter
from strict_quadrants import strict_area


def inputs(data: Path = DATA, base: Path = slots.BASE) -> dict[str, str]:
    """Check that the larger image library retains the same twelve binary targets."""
    compact_data.check(base / "data")
    compact_data.check(data, "expanded")
    require(
        np.array_equal(np.load(data / "masks.npy"), np.load(base / "data/masks.npy")),
        "Incompatible labels",
    )
    return outer.inputs()


def check_fit(
    root: Path, base: Path, cell: slots.Cell, lib: list[slots.Row], pins: dict[str, str]
) -> slots.Row:
    """Bind the fit history to the saved parameters and check normalisation statistics."""
    out = slots.verify_receipt(root, base, cell, lib, pins)
    weights = slots.directory(root, cell) / "weights.safetensors"
    require(
        sha(weights) == out["checkpoint_sha256"] and check_counter(weights) == 384,
        "Incorrect checkpoint or decoder updates",
    )
    return out


def execute(args: argparse.Namespace) -> None:
    """Run a bounded series of paired fits with explicit readiness and resume checks."""
    start = time.monotonic()
    require(math.isfinite(args.max_seconds) and args.max_seconds > 0, "A time budget is required")
    pins = inputs(args.data, args.base)
    rows, lib = slots.design(args.data, args.base)
    require(
        sha(args.weights / "aloe.safetensors") == trials.CFG["initial"]["aloe"]["sha256"],
        "Wrong initial weights",
    )
    if args.check:
        print(f"Verified {len(lib)} positions, {len(slots.cells())} paired fits and common inputs")
        return
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1,
        "Expose one deterministic local device",
    )
    root = args.out
    if args.resume:
        require(
            read_json(root / "design.json") == pins
            and read_csv(root / "library.csv") == [{k: str(v) for k, v in r.items()} for r in lib],
            "Different design on resume",
        )
    else:
        root.mkdir(parents=True, exist_ok=False)
        dump(root / "design.json", pins)
        table(root / "library.csv", lib)
    torch.use_deterministic_algorithms(mode=True)
    opt = argparse.Namespace(
        data=args.data, weights=args.weights, smoke_steps=0, reserve_gib=12, resume=args.resume
    )
    completed = []
    for i, cell in enumerate(slots.cells(), start=1):
        if time.monotonic() - start > args.max_seconds:
            raise TimeoutError("Budget expired at a fit boundary. Resume with --resume.")
        side, pool, fold, seed = cell
        opt.out = root / f"side{side}"
        opt.out.mkdir(exist_ok=True)
        config = deepcopy(trials.CFG)
        config["inputs"]["side"] = side
        update = (
            outer._train_recomputed  # noqa: SLF001 - reuse the exact pinned training function
            if side > outer.SC["checkpoint_above"]
            else fit.train
        )
        print(
            f"Start {i}/{len(slots.cells())} train {fold} at {side} with {pool} seed {seed}",
            flush=True,
        )
        with (
            patch.object(fit, "training_rows", slots.replace),
            patch.object(fit, "area_loss", strict_area),
            patch.object(fit, "train", update),
        ):
            fit.run_trial(
                opt,
                outer.SC["arm"],
                pool,
                fold,
                seed,
                {**pins, "training_side": str(side)},
                config,
                rows,
            )
        record = check_fit(root, args.base, cell, lib, pins)
        completed.append(record)
        print(f"Verified {i} after {time.monotonic() - start:.1f} seconds", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    if not (root / "complete.json").exists():
        table(root / "fits.csv", completed)
        dump(root / "complete.json", slots.completion(root))
    require(completed == slots.check(root, args.data, args.base), "Final evidence changed")
    print("All 36 fits verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=slots.ROOT)
    cli.add_argument("--weights", type=Path, default=PAPER / "weights")
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--base", type=Path, default=slots.BASE)
    cli.add_argument("--max-seconds", type=float, required=True)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    execute(cli.parse_args())
