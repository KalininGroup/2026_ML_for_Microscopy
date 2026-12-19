"""Cache predictions keyed only by revealed pixels, training membership and readout geometry."""

from __future__ import annotations

import argparse
import gc
import itertools
import math
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fit
import numpy as np
import torch
from common import DATA, VIEWS, dump, read_csv, read_json, require, samples, sha, table
from compact_data import check_images
from controller import HIGH, LOW, SE
from measure import REFERENCE, key
from network import Measurement, block_average
from safetensors import safe_open
from safetensors.torch import load_file
from scale_fit import PLAN, RUN, SC, trial_path, verify
from scale_map import BASE, FINE, SEEDS, Surface, map_name, routes

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

Row = dict[str, Any]


def predictions(
    nets: Sequence[torch.nn.Module], image: np.ndarray, side: int, tile: int, device: str
) -> np.ndarray:
    """Apply one image at a time with the encoder and decoder in evaluation mode.

    Args:
        nets: Three independently fitted weights in seed order.
        image: One paid, registered 1024-square greyscale image.
        side: Target field side after any block averaging.
        tile: Zero for a whole field, otherwise the width of one unresized tile.
        device: PyTorch device for inference.

    Returns:
        One float32 foreground probability map per seed, in row-major field order.
    """
    require(
        len(nets) == len(SEEDS)
        and all(not n.training for n in nets)
        and image.shape == (REFERENCE, REFERENCE)
        and image.dtype == np.uint8
        and side in SC["test_sides"]
        and (not tile or (side == REFERENCE and tile in SC["tiles"])),
        "Expected three fitted networks and valid sampling",
    )
    width = tile or side
    with torch.inference_mode():
        field = (
            block_average(torch.from_numpy(image.copy()).to(device)[None], side)[:, None] / 255.0
        )
        out = torch.empty((len(nets), side, side), device=device, dtype=torch.float32)
        for i, j in itertools.product(range(0, side, width), repeat=2):
            window = field[:, :, i : i + width, j : j + width].contiguous()
            for index, net in enumerate(nets):
                out[index, i : i + width, j : j + width] = net(window).float().softmax(1)[0, 1]
        return out.cpu().numpy()


def requested(
    episodes: list[Row], fold: str, train: int, *, starter_only: bool
) -> Iterator[tuple[Row, str, int, int]]:
    """List prediction cache entries without making any measurement decision."""
    for e in episodes:
        if e["specimen"] in samples(fold):
            continue
        if len(fold) == 1:
            if train == BASE and e["standard"]:
                for view in VIEWS:
                    yield e, view, BASE, 0
        elif e["standard"]:
            for fitted, grid, tile in routes():
                if fitted == train:
                    yield e, LOW, grid, tile
            for view in (SE, HIGH):
                yield e, view, train, 0
        elif train in (BASE, FINE) and not starter_only:
            for view in (LOW, SE, HIGH):
                yield e, view, train, 0


def check_counter(file: Path) -> int:
    """Verify that each decoder normalisation was updated once per training batch."""
    with safe_open(file, framework="pt", device="cpu") as source:
        keys = source.keys()
        counts = [int(source.get_tensor(k)) for k in keys if k.endswith("num_batches_tracked")]
    require(counts == [384] * 8, "Decoder statistics were updated more than once or incompletely")
    return counts[0]


def models(root: Path, fold: str, side: int, device: str) -> list[Measurement]:
    """Load an audited three-seed ensemble without optimisers or reference data."""
    out = []
    for seed in SEEDS:
        file = trial_path(root, side, fold, seed) / "weights.safetensors"
        check_counter(file)
        model = Measurement("aloe")
        model.load_state_dict(load_file(file, device="cpu"), strict=True)
        out.append(model.to(device).eval())
    return out


def compact_frames(folder: Path, episodes: list[Row]) -> tuple[list[Row], np.ndarray]:
    """Find each of the 48 starter frames by image ID in the compact training set."""
    images = check_images(folder)
    return compact_indices(read_csv(folder / "inventory.csv"), episodes), images


def compact_indices(inventory: list[dict[str, str]], episodes: list[Row]) -> list[Row]:
    """Translate IDs, never the positions of rows in the original 774-image store."""
    available = {int(row["image_id"]): row for row in inventory}
    require(
        len(available) == len(inventory) == 48
        and {int(row["row"]) for row in inventory} == set(range(48)),
        "Repeated compact image",
    )
    result = []
    for e in episodes:
        if e["standard"]:
            adjusted = {}
            for view in VIEWS:
                record = e["views"][view]
                item = available.pop(record["file_id"], None)

                if item is None:
                    raise ValueError("Missing starter image")
                require(
                    item["roi"] == e["roi"]
                    and view == f"{item['detector'].lower()}_{item['dwell']}",
                    "Substituted starter view",
                )
                adjusted[view] = {**record, "row": int(item["row"])}
            result.append({**e, "views": adjusted})
    require(len(result) == 12 and not available, "Incomplete compact set")
    return result


def validate_episodes(episodes: list[Row], *, starter_only: bool) -> None:
    """Require the selected population, including exactly twelve benchmark fields."""
    require(
        len(episodes) == (12 if starter_only else 133)
        and sum(e["standard"] for e in episodes) == 12,
        "Bad episode table",
    )


def cache(args: argparse.Namespace) -> None:
    """Verify all training records and write a separate sealed bank for each fold."""
    require(not args.out.exists() or args.resume, "Choose a fresh output")
    require(math.isfinite(args.max_seconds) and args.max_seconds > 0, "Invalid runtime")
    require(args.device == "cpu" or torch.cuda.is_available(), "No local CUDA")
    begin = time.monotonic()
    records = verify(args.fits)
    fit.configure(1701)
    args.out.mkdir(exist_ok=args.resume, parents=True)
    spec = {
        "training": records,
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "torch": str(torch.__version__),
        "starter_only": args.starter_only,
        "design": sha(PLAN),
    }
    marker = args.out / "request.json"
    if marker.is_file():
        require(read_json(marker) == spec, "Resume mismatch")
    else:
        dump(marker, spec)
    episodes = read_json(DATA / "episodes.json")
    if args.starter_only:
        episodes, frames = compact_frames(args.fits / "data", episodes)
    else:
        frames = np.load(DATA / "images.npy", mmap_mode="r")
    validate_episodes(episodes, starter_only=args.starter_only)
    output = {"request.json": sha(marker)}
    ledger = []
    for fold in [*SC["folds"], *SC["calibration_folds"]]:
        path = args.out / fold
        index = path / "index.json"
        if index.is_file():
            doc = read_json(index)
            require(doc["fold"] == fold, "Bad fold outputs")

        else:
            doc = _build_fold(args, fold, episodes, frames, begin)
            doc["request"] = sha(marker)
            dump(index, doc)
        ledger.extend(doc["entries"].values())
        output[fold + "/index.json"] = sha(index)
    expected = 12 * 3 * 8 + 3 * 8 * 4 + (0 if args.starter_only else 121 * 2 * 3)
    require(len(ledger) == expected, "Missing held-out predictions")
    if not (args.out / "complete.json").is_file():
        table(args.out / "latency.csv", ledger)
        output["latency.csv"] = sha(args.out / "latency.csv")
        dump(args.out / "complete.json", {"count": expected, "outputs": output})
    certificate = read_json(args.out / "complete.json")
    require(certificate["count"] == expected, "Incomplete bank")

    print("Predictions", len(ledger), "elapsed", round(time.monotonic() - begin, 2), flush=True)


def _build_fold(
    args: argparse.Namespace, fold: str, episodes: list[Row], frames: np.ndarray, begin: float
) -> Row:
    """Checkpoint each fit group atomically and record warmed, synchronous wall times."""
    dest = args.out / fold
    dest.mkdir(exist_ok=args.resume)
    entries: dict[str, Row] = {}
    for train in SC["train_sides"] if len(fold) == 2 else [BASE]:
        requests = list(requested(episodes, fold, train, starter_only=args.starter_only))
        ensemble = models(args.fits, fold, train, args.device)
        warmed: set[tuple[int, int]] = set()
        for e, view, side, tile in requests:
            if time.monotonic() - begin > args.max_seconds:
                raise TimeoutError("Inference cap at observation boundary")
            require(shutil.disk_usage(dest).free > 10 * 2**30, "Disk reserve")
            record = e["views"][view]
            image = frames[record["row"]]
            digest = key(image)
            name = map_name(digest, train, side, tile)
            file = dest / name
            receipt = dest / (name + ".json")
            require(name not in entries, "Duplicate pixel key within a fold")
            meta = {
                "fold": fold,
                "train": train,
                "grid": side,
                "tile": tile,
                "image": digest,
                "file_id": record["file_id"],
                "case": e["identifier"],
                "view": view,
                "specimen": e["specimen"],
                "starter": e["standard"],
            }
            if receipt.is_file():
                row = read_json(receipt)
                require(
                    args.resume and all((row[k] == v for k, v in meta.items())),
                    "Different observation on resume",
                )

            else:
                if (side, tile) not in warmed:
                    predictions(ensemble, np.zeros_like(image), side, tile, args.device)
                    warmed.add((side, tile))
                t = time.perf_counter()
                values = predictions(ensemble, image, side, tile, args.device)
                elapsed = 1000 * (time.perf_counter() - t)
                Surface.from_outputs(values, side)
                if file.exists():
                    require(
                        args.resume and np.array_equal(np.load(file, allow_pickle=False), values),
                        "Changed partial map",
                    )
                else:
                    tmp = dest / (name + ".partial.npy")
                    np.save(tmp, values, allow_pickle=False)
                    tmp.rename(file)
                row = {**meta, "milliseconds": elapsed, "sha256": sha(file)}
                dump(receipt, row)
            entries[name] = row
        print("train", fold, train, "outputs", len(requests), flush=True)
        del ensemble
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    return {"entries": entries, "fold": fold, "count": len(entries), "design": sha(PLAN)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fits", type=Path, default=RUN)
    cli.add_argument("--out", type=Path, default=RUN / "maps")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--starter-only", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--max-seconds", type=float, required=True)
    cache(cli.parse_args())
