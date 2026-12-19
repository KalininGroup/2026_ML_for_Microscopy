"""Train compact, exposure-matched ALOE at several whole-field sampling grids."""

from __future__ import annotations

import argparse
import gc
import itertools
import math
import os
import time
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import compact_data
import fit
import numpy as np
import torch
import trials
from common import (
    DATA,
    PAPER,
    dump,
    read_csv,
    read_json,
    require,
    sha,
    table,
    training_rows,
)
from strict_quadrants import strict_area
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from collections.abc import Iterator

PLAN = PAPER / "configs/scale-v1.json"
RUN = PAPER / "runs/scale-v1"
SC = read_json(PLAN)
Row = dict[str, Any]


def cells() -> list[tuple[int, str, int]]:
    """Schedule every outer fit, then the smaller set of inner error-estimation fits."""
    return [
        *itertools.product(SC["train_sides"], SC["folds"], SC["seeds"]),
        *itertools.product([SC["baseline_side"]], SC["calibration_folds"], SC["seeds"]),
    ]


def inputs() -> dict[str, str]:
    """Identify the matched experiment and the deterministic training settings."""
    require(
        SC["seeds"] == trials.SEEDS
        and SC["folds"] == ["01", "02", "12"]
        and SC["calibration_folds"] == ["0", "1", "2"]
        and SC["arm"] == "aloe_pair"
        and SC["pool"] == "compact"
        and SC["train_sides"] == [256, 512, 128]
        and len(set(cells())) == len(cells()) == 36,
        "Expected the locked compact comparison",
    )
    return {**trials.pins(), **trials.strict_pins(), "configs/scale-v1.json": sha(PLAN)}


def trial_path(root: Path, side: int, fold: str, seed: int) -> Path:
    """Locate a scale fit with the original naming and specimen conventions."""
    return trials.directory(root / f"side{side}", SC["arm"], SC["pool"], fold, seed)


def audit(root: Path, side: int, fold: str, seed: int) -> Row:
    """Recreate the declared training schedule and reject incompatible fits."""
    folder = trial_path(root, side, fold, seed)
    record = read_json(folder / "complete.json")
    rows = training_rows(read_csv(root / "data/inventory.csv"), fold, SC["pool"])
    ids = [int(r["image_id"]) for r in rows]
    original = training_rows(read_csv(DATA / "inventory.csv"), fold, SC["pool"])
    require(
        (side, fold, seed) in cells()
        and ids == [int(r["image_id"]) for r in original]
        and record["trial"]["pins"]["training_side"] == str(side)
        and all(
            record["trial"][k] == v
            for k, v in {
                "schema": fit.VERSION,
                "arm": SC["arm"],
                "pool": SC["pool"],
                "fold": fold,
                "seed": seed,
                "train_ids": ids,
                "encoder_sha256": trials.CFG["initial"]["aloe"]["sha256"],
                "smoke_steps": 0,
            }.items()
        )
        and record["initial_lr"] == trials.CFG["optimizer"],
        "Training membership, side or configuration changed",
    )
    outputs = record["outputs"]
    require(
        set(outputs) == {"schedule.npy", "train.csv", "weights.safetensors"}
        and (folder / "weights.safetensors").is_file(),
        "Damaged fit",
    )
    stacks = sorted({int(r["stack"]) for r in rows})
    groups = [stacks.index(int(r["stack"])) for r in rows]
    draws = fit.schedule(groups, 384, 2, 4, seed)
    saved = np.load(folder / "schedule.npy", allow_pickle=False)
    require(
        np.array_equal(draws, saved)
        and (np.asarray(groups)[saved[:, :, 2:]] == saved[:, :, :1]).all()
        and set(np.bincount(saved[:, :, 2:].ravel(), minlength=len(ids))) == {192 // len(fold)},
        "Wrong acquisition or exposure count",
    )
    history = read_csv(folder / "train.csv")
    require(
        [int(r["step"]) for r in history] == list(range(1, 385))
        and all(
            math.isfinite(float(r[k])) for r in history for k in ("loss", "grad_norm", "factor")
        )
        and record["fit_seconds"] > 0
        and record["peak_allocated"] > 0,
        "Bad fit history",
    )
    return {
        "side": side,
        "train": fold,
        "seed": seed,
        "images": len(ids),
        "pixels_per_update": 8 * side**2,
        "seconds": record["fit_seconds"],
        "peak_bytes": record["peak_allocated"],
        "device": record["device"],
        "schedule_sha256": outputs["schedule.npy"],
        "checkpoint_sha256": outputs["weights.safetensors"],
        "receipt_sha256": sha(folder / "complete.json"),
    }


def verify(root: Path) -> list[Row]:
    """Verify all 36 fits and the common minibatch schedule across outer grids."""
    compact_data.check_images(root / "data")
    inputs()
    records = [audit(root, *cell) for cell in cells()]
    for fold, seed in itertools.product(SC["folds"], SC["seeds"]):
        hashes = {
            r["schedule_sha256"] for r in records if r["train"] == fold and r["seed"] == seed
        }
        require(len(hashes) == 1, "Grid-dependent acquisition order")
    require(len({r["checkpoint_sha256"] for r in records}) == len(records), "Repeated weights")
    return records


@contextmanager
def recompute(net: torch.nn.Module) -> Iterator[None]:
    """Rematerialise expensive layers while preserving the original eight-image batch.

    During the backward pass PyTorch reruns each decoder block. Restore any
    updated normalisation buffers on that second call, including an early exit.
    The encoder blocks have no running statistics. Parameter identity, training
    order, group membership and the saved state dictionary stay unchanged.
    """
    layers = [
        net.get_submodule("net.encoder.vision_model.embeddings"),
        *net.get_submodule("net.encoder.vision_model.encoder.layers").children(),
        net.get_submodule("net.segmentation_head"),
    ]
    with ExitStack() as stack:
        for module in layers:
            wrapped = partial(checkpoint, module.forward, use_reentrant=False)
            stack.enter_context(patch.object(module, "forward", wrapped))
        for module in net.get_submodule("net.decoder.blocks").children():
            wrapped = partial(
                checkpoint,
                module.forward,
                use_reentrant=False,
                context_fn=partial(_contexts, module),
            )
            stack.enter_context(patch.object(module, "forward", wrapped))
        yield


def execute(args: argparse.Namespace) -> None:
    """Execute the locked fits locally with resume checks and a wall-clock cap."""
    root = args.out
    require(
        torch.cuda.is_available()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and math.isfinite(args.max_seconds)
        and args.max_seconds > 0,
        "Expected one local CUDA device with deterministic matrix operations and a budget",
    )
    pins = inputs()
    start = time.monotonic()
    if args.resume:
        require(read_json(root / "design.json") == pins, "Different study on resume")
    else:
        root.mkdir(parents=True, exist_ok=False)
        dump(root / "design.json", pins)
        compact_data.build(root / "data")
    compact_data.check(root / "data")
    rows = read_csv(root / "data/inventory.csv")
    torch.use_deterministic_algorithms(mode=True)
    opt = argparse.Namespace(
        data=root / "data", weights=args.weights, smoke_steps=0, reserve_gib=12, resume=args.resume
    )
    for idx, (side, fold, seed) in enumerate(cells(), start=1):
        if time.monotonic() - start > args.max_seconds:
            raise TimeoutError("Budget expired at a fit boundary. Resume with --resume.")
        opt.out = root / f"side{side}"
        opt.out.mkdir(exist_ok=True)
        config = deepcopy(trials.CFG)
        config["inputs"]["side"] = side
        update = _train_recomputed if side > SC["checkpoint_above"] else _ORIGINAL_TRAIN
        print(f"Starting {idx}/{len(cells())}: {side} / train {fold} / seed {seed}", flush=True)
        with patch.object(fit, "area_loss", strict_area), patch.object(fit, "train", update):
            fit.run_trial(
                opt,
                SC["arm"],
                SC["pool"],
                fold,
                seed,
                {**pins, "training_side": str(side)},
                config,
                rows,
            )
        audit(root, side, fold, seed)
        gc.collect()
        torch.cuda.empty_cache()
    result = verify(root)
    if not (root / "complete.json").exists():
        table(root / "fits.csv", result)
        dump(
            root / "complete.json",
            {
                "fits": len(result),
                "outputs": {name: sha(root / name) for name in ("design.json", "fits.csv")},
            },
        )
    require(
        read_json(root / "complete.json")
        == {
            "fits": len(result),
            "outputs": {name: sha(root / name) for name in ("design.json", "fits.csv")},
        }
        and read_csv(root / "fits.csv") == [{k: str(v) for k, v in row.items()} for row in result],
        "Mismatched final summary",
    )
    print("All paired fits verified.", flush=True)


_ORIGINAL_TRAIN = fit.train


def _train_recomputed(net: fit.Measurement, *args: Any, **kwargs: Any) -> list[Row]:
    """Keep the original optimiser and training loop unchanged."""
    with recompute(net):
        return _ORIGINAL_TRAIN(net, *args, **kwargs)


@contextmanager
def _restore(module: torch.nn.Module) -> Iterator[None]:
    """Undo only buffer writes from a checkpoint's backward replay."""
    saved = [(t, t.detach().clone()) for t in module.buffers()]
    try:
        yield
    finally:
        with torch.no_grad():
            for ptr, original in saved:
                ptr.copy_(original)


def _contexts(layer: torch.nn.Module) -> tuple[nullcontext[None], Any]:
    """Only enable restoration for recomputation, after the true forward pass."""
    return nullcontext(), _restore(layer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=RUN)
    cli.add_argument("--weights", type=Path, default=PAPER / "weights")
    cli.add_argument("--max-seconds", type=float, required=True)
    cli.add_argument("--resume", action="store_true")
    execute(cli.parse_args())
