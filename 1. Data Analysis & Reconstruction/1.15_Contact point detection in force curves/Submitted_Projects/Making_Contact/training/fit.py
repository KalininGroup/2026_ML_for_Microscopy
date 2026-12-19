# Author: William W. Hyatt II

"""Refit all deployment weights on private, pre-filtered AFM retractions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import xgboost

from afm_contact import cnn_model, contact_model, curves, inference, rescnn, v2_models
from . import pretrain


SEEDS = (801, 802, 803)
RAW_BATCH = 128
FINETUNE_EPOCHS = 20
N = contact_model.N_POINTS


def raw_matrix(path, supervised):
    """Check the raw curves for invalid values, flat signals and matches to annotated curves."""
    if not path.is_file() or path.suffix.lower() != ".npy":
        raise ValueError("--raw requires a .npy file containing calibrated forces in nN")
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if (not isinstance(raw, np.memmap) or raw.ndim != 2 or raw.shape[1] != N
            or len(raw) < 1 or raw.dtype.kind != "f"):
        raise ValueError(f"Use a nonempty floating-point (curves, {N}) array in nN")
    known = {row.tobytes() for row in np.asarray(supervised, dtype=np.float32) + 0.0}
    for start in range(0, len(raw), 4096):
        block = np.asarray(raw[start:start+4096], dtype=np.float32) + 0.0
        if not np.isfinite(block).all() or np.any(block.max(axis=1) == block.min(axis=1)):
            raise ValueError("Raw forces must be finite and nonflat at float32 precision")
        if any(row.tobytes() in known for row in block):
            raise ValueError("Raw inputs contain a supervised curve. Remove all supervised pixels.")
    return raw


def raw_batches(raw, seed):
    """Shuffle the raw curves and load one batch at a time."""
    order = np.arange(len(raw))
    np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(raw), RAW_BATCH):
        if start and start % (RAW_BATCH * 1000) == 0:
            print(f"  Seed {seed} read {start:,} of {len(raw):,} raw curves", flush=True)
        yield np.asarray(raw[order[start:start+RAW_BATCH]], dtype=np.float32)


def fit(data, raw, out, device="cpu"):
    """Train XGBoost, the compact CNN and three U-Nets and save their weights."""
    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose a new --out directory. Existing files are preserved.")
    if not data.is_dir():
        raise ValueError("--data requires a directory of annotated retraction CSV files")
    device = rescnn.resolve_device(device)
    labels = curves.load_training(data)
    force, target = labels.force, labels.target
    raw = raw_matrix(raw, force)
    steps = math.ceil(len(raw) / RAW_BATCH)
    out.mkdir(parents=True, exist_ok=False)
    run = dict(supervised_curves=len(force), annotations=len(labels.annotations),
               raw_curves=len(raw), raw_batch=RAW_BATCH, ssl_steps_per_seed=steps,
               unet_seeds=SEEDS, unet_device=str(device), unet_spec=pretrain.spec(FINETUNE_EPOCHS),
               xgb_seed=42, xgb_rounds=80, cnn_seed=100, cnn_epochs=18,
               numpy=np.__version__, torch=str(torch.__version__), xgboost=xgboost.__version__)
    history = {}
    print(f"Fitting XGBoost on {len(force):,} supervised curves", flush=True)
    tree = contact_model.train_model(contact_model.features(force), target, threads=2,
                                     rounds=run["xgb_rounds"], history=history.setdefault("xgb", []))
    print("Fitting compact CNN on CPU", flush=True)
    compact = cnn_model.train_model(cnn_model.features(force), target, threads=2,
                                    device="cpu", epochs=run["cnn_epochs"], seed=run["cnn_seed"],
                                    history=history.setdefault("cnn", []))
    torch.set_num_threads(1)
    models = []
    for seed in SEEDS:
        print(f"Training U-Net seed {seed} on {device} with {steps:,} masked-force steps "
              f"and {FINETUNE_EPOCHS} supervised epochs", flush=True)
        net = pretrain.train(force, target, raw_batches(raw, seed), device=device,
                             seed=seed, ssl_steps=steps, finetune_epochs=FINETUNE_EPOCHS,
                             history=history.setdefault(f"unet_{seed}", []))
        models.append(net.cpu())
    contact_model.save(tree, out/"xgb.ubj")
    cnn_model.save(compact, out/"cnn.pt")
    v2_models.save(models, out/"pretrained.pt", run["unet_spec"])
    with (out/"training.json").open("x", encoding="utf-8") as log:
        json.dump(dict(**run, history=history), log, indent=2, allow_nan=False)
        log.write("\n")
    inference.save_checksums(out)
    print(f"Saved deployment weights and checksums to {out}", flush=True)


def main(argv=None):
    """Read the file paths and device settings from the command line and start training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Directory of human-labeled CSVs")
    parser.add_argument("--raw", required=True, type=Path, help="Eligible unlabeled force matrix in nN")
    parser.add_argument("--out", required=True, type=Path, help="New model directory")
    parser.add_argument("--device", default="cpu", help="U-Net device, for example cpu or cuda:0")
    args = parser.parse_args(argv)
    try:
        fit(**vars(args))
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
