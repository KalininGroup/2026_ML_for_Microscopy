"""Repeat the original 512 training and save first-image measurements before scoring."""

from __future__ import annotations

import argparse
import gc
import itertools
import os
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import compact_data
import fit
import torch
import trials
from common import DATA, PAPER, dump, read_csv, read_json, require, samples, table
from controller import LOW
from field_replay import Dataset, Replay
from scale_calibration import CFG
from scale_fit import RUN, SC, _train_recomputed, inputs, trial_path
from scale_map import FINE, SEEDS, Surface, hard
from scale_native_fit import verify_fit
from scale_predict import models, predictions
from scale_replay import Records
from strict_quadrants import strict_area

ROOT = PAPER / "runs/scale-repeat-v1"
Row = dict[str, Any]


def verify_original(base: Path, fold: str, seed: int) -> Row:
    """Check that the training arguments and the delivered starter pixels are unchanged."""
    record = read_json(trial_path(base, FINE, fold, seed) / "complete.json")
    recipe = {**inputs(), "training_side": str(FINE)}
    require(
        all(record["trial"]["pins"][key] == value for key, value in recipe.items())
        and record["trial"]["smoke_steps"] == 0
        and record["initial_lr"] == trials.CFG["optimizer"]
        and record["trial"]["encoder_sha256"] == trials.CFG["initial"]["aloe"]["sha256"],
        "Training configuration changed since the first execution",
    )
    return record


def repeat(folder: Path, base: Path, weights: Path, *, resume: bool) -> None:
    """Use exactly the original checkpointed full-batch execution at 512.

    Args:
        folder: Destination for one complete repetition of the nine fits.
        base: First execution and its staged 48-image training packet.
        weights: Folder containing the same pretrained encoder.
        resume: Verify complete fits and skip those that match.
    """
    (folder / f"side{FINE}").mkdir(exist_ok=resume, parents=True)
    opt = argparse.Namespace(
        data=base / "data",
        out=folder / f"side{FINE}",
        weights=weights,
        smoke_steps=0,
        reserve_gib=2,
        resume=resume,
    )
    inventory = read_csv(opt.data / "inventory.csv")
    cfg = deepcopy(trials.CFG)
    cfg["inputs"]["side"] = FINE
    fits = []
    for fold, seed in itertools.product(SC["folds"], SEEDS):
        first = verify_original(base, fold, seed)
        print(f"Execution {folder.name}, train {fold}, seed {seed}", flush=True)
        with (
            patch.object(fit, "area_loss", strict_area),
            patch.object(fit, "train", _train_recomputed),
        ):
            fit.run_trial(
                opt,
                SC["arm"],
                SC["pool"],
                fold,
                seed,
                {**inputs(), "training_side": str(FINE)},
                cfg,
                inventory,
            )
        row = verify_fit(folder, base, FINE, fold, seed)
        now = read_json(trial_path(folder, FINE, fold, seed) / "complete.json")
        fits.append(
            {
                **row,
                "same_runtime": all(
                    first[k] == now[k] for k in ("torch", "cuda", "cudnn", "python", "device")
                ),
                "same_weights": first["outputs"]["weights.safetensors"]
                == row["checkpoint_sha256"],
                "same_history": first["outputs"]["train.csv"] == now["outputs"]["train.csv"],
            }
        )
        gc.collect()
        torch.cuda.empty_cache()
    table(folder / "fits.csv", fits)


def record(folder: Path, dest: Path, device: str) -> None:
    """Issue the ensemble and three seed masks for each held-out short BSE image.

    Args:
        folder: The nine 512 fits for the current execution.
        dest: New directory for masks and the decision ledger.
        device: PyTorch device for inference.
    """
    source = Dataset(DATA / "starter")
    events = [e for e in read_json(DATA / "episodes.json") if e["standard"]]
    require(len(events) == 12, "Missing starter fields")
    log = Records(dest)
    fit.configure(1701)
    for fold in SC["folds"]:
        nets = models(folder, fold, FINE, device)
        for event in events:
            if event["specimen"] in samples(fold):
                continue
            stream = Replay(event, source.image)
            crop = stream.request(LOW).image
            responses = Surface.from_outputs(predictions(nets, crop, FINE, 0, device), FINE)
            log.store(event, stream, "low_512", hard(responses.probability))
            for seed, grid in zip(SEEDS, responses.fitted, strict=True):
                log.store(event, stream, "low_512", hard(grid), seed=seed)
        del nets
    dump(dest / "decisions.json", log.rows)


def execute(args: argparse.Namespace) -> None:
    """Keep each repeat separate from the original nine fits.

    Args:
        args: Input and output directories with optional validation or resume mode.

    Raises:
        ValueError: A training recipe changed or deterministic local CUDA is unavailable.
    """
    compact_data.check(args.base / "data")
    for fold, seed in itertools.product(SC["folds"], SEEDS):
        verify_original(args.base, fold, seed)
    if args.check:
        print("All nine 512 recipes match the first execution.")
        return
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and torch.cuda.is_available(),
        "Expected local CUDA with deterministic matrix operations",
    )
    torch.use_deterministic_algorithms(mode=True)
    for i in range(2, 2 + CFG["reruns"]):
        folder = args.out / str(i)
        repeat(folder, args.base, args.weights, resume=args.resume)
        dest = folder / "predictions"
        if not (args.resume and (dest / "decisions.json").is_file()):
            record(folder, dest, "cuda")
    print("Both repeat executions complete.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--base", type=Path, default=RUN)
    cli.add_argument("--weights", type=Path, default=PAPER / "weights")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    execute(cli.parse_args())
