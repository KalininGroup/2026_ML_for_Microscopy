"""Load SEM-FASTGym volumes as arrays, and the splits used here."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np


def load_volume(root: Path, volume_id: str, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 [n, H, W], lattice coordinates int [n, 3] as (iz, ix, iy))."""
    if cache is not None and (cache / f"{volume_id}.npz").exists():
        with np.load(cache / f"{volume_id}.npz") as z:
            return z["images"], z["coords"]
    from PIL import Image

    folder = root / volume_id
    images, coords = [], []
    with open(folder / "dataset_labels.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            images.append(np.asarray(Image.open(folder / row["filename"]).convert("L"), dtype=np.uint8))
            coords.append((int(row["iz"]), int(row["ix"]), int(row["iy"])))
    images_a, coords_a = np.stack(images), np.asarray(coords, dtype=np.int16)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = cache / f".{volume_id}.{os.getpid()}.npz"  # write then rename: other runs may read at the same time
        np.savez(tmp, images=images_a, coords=coords_a)
        tmp.replace(cache / f"{volume_id}.npz")
    return images_a, coords_a


def kit_folds(folds_json: Path) -> list[dict]:
    """The kit's 5-fold split: random over volumes."""
    return [{"name": f"kit{f['fold']}", "train": f["train"], "test": f["val"]} for f in json.loads(folds_json.read_text())["folds"]]


def session_folds(volumes_csv: Path) -> list[dict]:
    """Leave-one-session-out: all volumes acquired on one date are held out together.

    The kit's split is random over volumes, so volumes recorded in the same session (same
    specimen, same settings) land on both sides. This split asks the harder question.
    """
    with open(volumes_csv, newline="") as handle:
        rows = list(csv.DictReader(handle))
    dates = sorted({r["acquired_date"] for r in rows})
    return [{"name": f"session_{d}", "train": [r["volume_id"] for r in rows if r["acquired_date"] != d],
             "test": [r["volume_id"] for r in rows if r["acquired_date"] == d]} for d in dates]


def inner_split(train: list[str], n_val: int = 4, seed: int = 0) -> tuple[list[str], list[str]]:
    """Take ``n_val`` training volumes out for model selection (never the test volumes)."""
    order = np.random.default_rng(seed).permutation(len(train))
    val = sorted(train[i] for i in order[:n_val])
    return sorted(v for v in train if v not in val), val
