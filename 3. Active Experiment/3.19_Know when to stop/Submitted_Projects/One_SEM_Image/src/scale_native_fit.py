"""Run paired ALOE at native resolution without splitting the normalisation batch."""

from __future__ import annotations

import argparse
import gc
import itertools
import os
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import compact_data
import fit
import torch
import trials
from common import PAPER, read_csv, read_json, require, table
from scale_fit import RUN, SC, _contexts, trial_path
from scale_predict import check_counter
from scale_receipts import members, verify_one
from strict_quadrants import strict_area
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torch import Tensor, nn


ROOT = PAPER / "runs/native-v1"
SIDES = (max(SC["test_sides"]), SC["challenge_side"])
_TRAIN = fit.train
Row = dict[str, Any]


@contextmanager
def recompute(net: nn.Module) -> Iterator[None]:
    """Stage activations in host memory and recompute image-local operations.

    Args:
        net: Paired ALOE with four decoder blocks. Both uncentred batch norms in
            each block still see all eight images and update their buffers once.
    """
    encoder = net.get_submodule("net.encoder.vision_model")
    decoder = net.get_submodule("net.decoder.blocks")
    head = net.get_submodule("net.segmentation_head")
    embeddings = encoder.get_submodule("embeddings")
    layers = encoder.get_submodule("encoder.layers")
    with ExitStack() as stack:
        stack.enter_context(torch.autograd.graph.save_on_cpu(pin_memory=True))
        stem = embeddings.get_submodule("conv_stem.stem")
        for layer in (*stem.children(), *layers.children()):
            wrapped = partial(checkpoint, layer.forward, use_reentrant=False)
            stack.enter_context(patch.object(layer, "forward", wrapped))
        for block in decoder.children():
            stack.enter_context(patch.object(block, "forward", partial(_decode, block)))
        stack.enter_context(patch.object(head, "forward", partial(_logits, head.forward)))
        yield


def cells() -> list[tuple[int, str, int]]:
    """Pair both resolutions by training specimens and initialisation."""
    return list(itertools.product(SIDES, SC["folds"], SC["seeds"]))


def verify_fit(root: Path, base: Path, side: int, fold: str, seed: int) -> Row:
    """Check training membership, all 384 draws and the matched 512 schedule.

    Args:
        root: Training folder for the two new grids.
        base: Original compact scale experiment, including its 48 registered frames.
        side: New training side in pixels.
        fold: The two training specimens.
        seed: Initialisation and scheduling seed.

    Returns:
        Fit details and recorded resource use for the paired comparison.
    """
    folder = trial_path(root, side, fold, seed)
    data = base / "data"
    rows = members(read_csv(data / "inventory.csv"), fold, read_csv(data / "train.csv"))
    record = read_json(folder / "complete.json")
    partner = read_json(trial_path(base, 512, fold, seed) / "complete.json")
    require(
        record["initial_lr"] == partner["initial_lr"] == trials.CFG["optimizer"]
        and record["trial"]["encoder_sha256"] == partner["trial"]["encoder_sha256"]
        and record["trial"]["train_ids"] == partner["trial"]["train_ids"]
        and record["outputs"]["schedule.npy"] == partner["outputs"]["schedule.npy"],
        "Training inputs or updates differ from the original 512 run",
    )
    row = {
        "side": side,
        "train": fold,
        "seed": seed,
        "images": len(rows),
        "pixels_per_update": 8 * side**2,
        "seconds": record["fit_seconds"],
        "peak_bytes": record["peak_allocated"],
        "device": record["device"],
        "updates": check_counter(folder / "weights.safetensors"),
        "checkpoint_sha256": record["outputs"]["weights.safetensors"],
    }
    verified = verify_one(root, row, rows)
    row["uses_per_image"] = verified["uses_per_image"]
    return row


def execute(args: argparse.Namespace) -> None:
    """Run the compact native comparison and matching control without scoring.

    Args:
        args: Original scale study, encoder weights, output directory and run mode.

    Raises:
        ValueError: Training membership or deterministic device settings differ.
    """
    data = args.base / "data"
    compact_data.check(data)
    inventory = read_csv(data / "inventory.csv")
    require(
        torch.cuda.is_available()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
        "Select the local device and set CUBLAS_WORKSPACE_CONFIG before launch",
    )
    for fold, seed in itertools.product(SC["folds"], SC["seeds"]):
        expected = members(inventory, fold, read_csv(data / "train.csv"))
        reference = read_json(trial_path(args.base, 512, fold, seed) / "complete.json")
        require(
            reference["trial"]["train_ids"] == [int(e["image_id"]) for e in expected],
            "Unexpected training IDs in the original experiment",
        )
    if args.check:
        print("All 18 matched fits are ready.")
        return
    torch.use_deterministic_algorithms(mode=True)
    torch.cuda.set_per_process_memory_fraction(0.88)
    args.out.mkdir(parents=True, exist_ok=args.resume)
    options = argparse.Namespace(
        data=data,
        weights=args.weights,
        smoke_steps=0,
        reserve_gib=2,
        resume=args.resume,
    )
    results = []
    for index, (side, fold, seed) in enumerate(cells(), start=1):
        print(f"Starting {index}/{len(cells())} at {side}, train {fold}, seed {seed}", flush=True)
        options.out = args.out / f"side{side}"
        options.out.mkdir(exist_ok=True)
        config = deepcopy(trials.CFG)
        config["inputs"]["side"] = side
        recipe = {
            **trials.pins(),
            **trials.strict_pins(),
            "training_side": str(side),
            "memory": "imagewise_convolution_full_batch_normalisation",
        }
        with patch.object(fit, "area_loss", strict_area), patch.object(fit, "train", _train):
            fit.run_trial(options, "aloe_pair", "compact", fold, seed, recipe, config, inventory)
        results.append(verify_fit(args.out, args.base, side, fold, seed))
        gc.collect()
        torch.cuda.empty_cache()
    table(args.out / "fits.csv", results)
    print("All 18 fits reproduced the original image order and batch schedule.")


def _train(net: fit.Measurement, *args: Any, **kwargs: Any) -> list[Row]:
    """Reuse the original update loop with the same memory strategy at both sides."""
    with recompute(net):
        return _TRAIN(net, *args, **kwargs)


def _expand(layer: nn.Module, value: Tensor, skip: Tensor | None) -> Tensor:
    """Run the first convolution after reproducing the block's original upsampling.

    Args:
        layer: First convolution of the current decoder block.
        value: Lower resolution image features.
        skip: Lateral features or None for the last block.

    Returns:
        Features before batch normalisation.
    """
    if skip is not None:
        value = F.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        value = torch.cat((value, skip), dim=1)
    else:
        value = F.interpolate(value, scale_factor=2.0, mode="bilinear", align_corners=False)
    return layer(value)


def _decode(block: nn.Module, x: Tensor, skip: Tensor | None = None) -> Tensor:
    """Join all images after each convolution, before calculating the batch statistics.

    Args:
        block: One decoder block with two convolutions and two normalisation layers.
        x: Coarser feature tensor for all eight images.
        skip: Matching encoder tensor or None for the last block.

    Returns:
        The decoded features for the entire batch.
    """
    inputs = x.split(1)
    lateral = skip.split(1) if skip is not None else (None,) * len(inputs)
    conv1 = block.get_submodule("conv1")
    conv2 = block.get_submodule("conv2")
    bn1 = block.get_submodule("bn1")
    bn2 = block.get_submodule("bn2")
    first = torch.cat(
        [
            checkpoint(_expand, conv1, a, b, use_reentrant=False)
            for a, b in zip(inputs, lateral, strict=True)
        ]
    )
    hidden = checkpoint(bn1, first, use_reentrant=False, context_fn=partial(_contexts, bn1))
    del first
    second = torch.cat([checkpoint(conv2, v, use_reentrant=False) for v in hidden.split(1)])
    del hidden
    return checkpoint(bn2, second, use_reentrant=False, context_fn=partial(_contexts, bn2))


def _logits(forward: Callable[..., Tensor], data: Tensor) -> Tensor:
    """Join the image-wise head outputs before computing any component of the loss."""
    return torch.cat([checkpoint(forward, x, use_reentrant=False) for x in data.split(1)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--base", type=Path, default=RUN)
    cli.add_argument("--weights", type=Path, default=PAPER / "weights")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    execute(cli.parse_args())
