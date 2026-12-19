"""Produce a content-addressed prediction cache without opening test labels."""

from __future__ import annotations

import argparse
import gc
import itertools
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from common import DATA, FOLDS, PAPER, VIEWS, dump, read_json, require, samples, sha
from fit import configure
from measure import SIDE, Estimate, key
from network import Measurement, block_average
from safetensors.torch import load_file
from scipy.ndimage import gaussian_filter
from trials import CFG, SEEDS, TRIALS, directory, verify

CACHE = PAPER / "runs/pixels-v1"


class Ensemble:
    """Load verified independently trained networks and score one observation at a time."""

    def __init__(self, run: Path, arm: str, pool: str, fold: str, device: str) -> None:
        """Check model and training provenance before looking at image data."""
        self.nets = []
        self.receipts = []
        self.device = device
        for seed in SEEDS:
            receipt = verify(run, arm, pool, fold, seed)
            net = Measurement(arm.split("_", 1)[0])
            file = directory(run, arm, pool, fold, seed) / "weights.safetensors"
            net.load_state_dict(load_file(file, device="cpu"), strict=True)
            self.nets.append(net.to(device).eval())
            self.receipts.append(receipt)

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> Estimate:
        """Run all three independent weights on a revealed grey crop at full FP32."""
        x = (
            block_average(torch.from_numpy(image.copy()).to(self.device)[None], SIDE)[:, None]
            / 255.0
        )
        probabilities = torch.cat([net(x).float().softmax(1)[:, 1] for net in self.nets])
        return Estimate.from_outputs(image, probabilities.cpu().numpy())


def smooth(image: np.ndarray, dwell_ratio: float) -> np.ndarray:
    """Blur low BSE under a white-noise thought experiment without charging any view."""
    require(dwell_ratio >= 1, "Incorrect dwell ratio")
    return gaussian_filter(
        image.astype(np.float32), math.sqrt(dwell_ratio) / (2 * math.sqrt(math.pi)), mode="reflect"
    )


def inputs(fold: str, *, extended: bool) -> list[dict[str, Any]]:
    """Outer models predict held-out episodes and inner models predict standard fields only."""
    items = read_json(DATA / "episodes.json")
    excluded = samples(fold)
    chosen = [
        e
        for e in items
        if e["specimen"] not in excluded and (e["standard"] or (extended and len(fold) == 2))
    ]
    require(
        sum(int(e["standard"]) for e in chosen) == 4 * (3 - len(fold)),
        "Unexpected official inputs",
    )
    return chosen


def compute(args: argparse.Namespace, arm: str, pool: str, fold: str, frames: np.ndarray) -> None:
    """Pin each ensemble and record one output per observation, with no access to labels."""
    episodes = inputs(fold, extended=not args.standard_only)
    name = f"{arm}-{pool}-train{fold}"
    target = args.out / name
    start = time.monotonic()
    signature = {
        "schema": "pixels-v1",
        "arm": arm,
        "pool": pool,
        "fold": fold,
        "episodes": [e["identifier"] for e in episodes],
        "software": {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    }
    if target.exists():
        manifest = read_json(target / "index.json")
        require(
            args.resume and all(manifest[k] == v for k, v in signature.items()),
            "Mismatched cache request",
        )

        require(
            manifest["training"] == [verify(args.trials, arm, pool, fold, seed) for seed in SEEDS],
            "Training drift",
        )
        print("Checked", name, flush=True)
        return
    require(shutil.disk_usage(args.out).free > 6 * 2**30, "Disk reserve")
    engine = Ensemble(args.trials, arm, pool, fold, args.device)
    stage = args.out / f"partial-{name}"
    stage.mkdir(exist_ok=False)
    blobs = {}
    rows = []
    for e in episodes:
        for view in VIEWS:
            rec = e["views"][view]
            raw = frames[rec["row"]]
            variants = {"raw": raw}
            if view == "bse_low" and e["standard"] and len(fold) == 2:
                variants["smoothed"] = smooth(
                    raw, e["views"]["bse_high"]["dwell_s"] / rec["dwell_s"]
                )
            for variant, image in variants.items():
                digest = key(image)
                require(digest not in blobs, "Repeated image within a split")
                estimate = engine(image)
                path = stage / f"{digest}.npz"
                estimate.write(path)
                blobs[digest] = sha(path)
                rows.append(
                    {
                        "episode": e["identifier"],
                        "sample": e["specimen"],
                        "official": e["standard"],
                        "id": rec["file_id"],
                        "view": view,
                        "variant": variant,
                        "key": digest,
                    }
                )
    require(len(blobs) == len(episodes) * 4 + (4 if len(fold) == 2 else 0), "Missing output")
    dump(
        stage / "index.json",
        {
            **signature,
            "training": engine.receipts,
            "blobs": blobs,
            "inputs": rows,
            "seconds": time.monotonic() - start,
        },
    )
    stage.rename(target)
    print(name, len(blobs), "observations", round(time.monotonic() - start, 1), "s", flush=True)


def main() -> None:
    """Write all specified held-out predictions with no per-image labels or scores."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=Path, default=TRIALS)
    p.add_argument("--out", type=Path, default=CACHE)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--arms", nargs="+", default=CFG["arms"], choices=CFG["arms"])
    p.add_argument("--pools", nargs="+", default=CFG["pools"], choices=CFG["pools"])
    p.add_argument("--folds", nargs="+", default=list(FOLDS), choices=FOLDS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--standard-only", action="store_true")
    args = p.parse_args()
    configure(1701)

    frames = np.load(DATA / "images.npy", mmap_mode="r")
    args.out.mkdir(parents=True, exist_ok=True)
    for arm, pool, fold in itertools.product(args.arms, args.pools, args.folds):
        compute(args, arm, pool, fold, frames)
        gc.collect()


if __name__ == "__main__":
    main()
