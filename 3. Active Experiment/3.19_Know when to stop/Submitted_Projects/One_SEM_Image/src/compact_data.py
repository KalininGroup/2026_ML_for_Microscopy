"""Rebuild the 48-frame training data using only the supplied compact crops and split."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from common import (
    DATA,
    FOLDS,
    read_csv,
    read_json,
    require,
    table,
    training_rows,
)
from field_replay import Dataset
from integrity import references


def check(directory: Path, pool: str = "compact") -> None:
    """Check the image stack and every specimen split before training.

    Args:
        directory: Folder containing the registered images, masks and assignments.
        pool: Starter images only, or all acquisitions on the training specimens.

    Raises:
        ValueError: A field, detector, assignment or target does not match the data.
    """
    check_images(directory, pool)
    masks = np.load(directory / "masks.npy", mmap_mode="r")
    require(
        masks.shape == (12, 1024, 1024) and np.isin(masks, [0, 1]).all(),
        "Expected twelve binary segmentation masks",
    )


def check_images(directory: Path, pool: str = "compact") -> np.ndarray:
    """Validate acquisition identities and specimen splits without reading any labels.

    Args:
        directory: Folder with the image stack, inventory and split assignments.
        pool: Starter images only, or all acquisitions on the training specimens.

    Returns:
        Read-only, memory-mapped image stack in inventory order.
    """
    inventory = read_csv(directory / "inventory.csv")
    training = [r for r in read_csv(directory / "train.csv") if r["pool"] == pool]
    images = np.load(directory / "images.npy", mmap_mode="r")
    expected = 48 if pool == "compact" else 774
    require(
        len(inventory) == expected
        and images.shape == (expected, 1024, 1024)
        and images.dtype == np.uint8,
        "Unexpected number or size of training images",
    )
    require(
        [int(r["row"]) for r in inventory] == list(range(expected)),
        "Image order differs from inventory",
    )
    for fold in FOLDS:
        rows = training_rows(inventory, fold, pool)
        assigned = [r for r in training if r["training_specimens"] == fold]
        require(
            [(r["sample"], r["roi"], r["image_id"]) for r in rows]
            == [(r["sample"], r["field"], r["image_id"]) for r in assigned],
            f"Training membership differs for fold {fold}",
        )
    fields = {e["roi"]: e for e in read_json(DATA / "episodes.json") if e["standard"]}
    for row in inventory:
        field = fields[row["roi"]]
        require(
            int(row["stack"]) == field["stack"] and row["sample"] == field["specimen"],
            "Image assigned to the wrong field",
        )
        if row["compact"] == "1":
            view = row["detector"].lower() + "_" + row["dwell"]
            frame = field["views"].get(view)
            require(
                frame is not None
                and int(row["image_id"]) == frame["file_id"]
                and float(row["dwell_s"]) == frame["dwell_s"],
                "Starter detector or dwell differs from the acquisition record",
            )
    return images


def build(dest: Path, source: Path = DATA) -> None:
    """Build the input packet from starter crops, intentionally ignoring the full frame stack."""
    require(not dest.exists(), "Use a fresh compact input folder")
    dataset = Dataset(source / "starter")
    refs = references(source, dataset)
    inventory = read_csv(source / "inventory.csv")
    starter = [r for r in inventory if r["compact"] == "1"]
    training = [r for r in read_csv(source / "train.csv") if r["pool"] == "compact"]
    lookup = {d["file_id"]: (r["roi"], v) for r in dataset.regions for v, d in r["views"].items()}
    require(len(starter) == len(lookup) == 48, "Starter set differs")
    dest.mkdir(exist_ok=False, parents=True)
    pixels = np.lib.format.open_memmap(
        dest / "images.npy", mode="w+", dtype="uint8", shape=(48, 1024, 1024)
    )
    labels = np.zeros((12, 1024, 1024), np.uint8)
    for i, item in enumerate(starter):
        roi, v = lookup[int(item["image_id"])]
        require(
            roi == item["roi"] and v == item["detector"].lower() + "_" + item["dwell"], "Wrong ID"
        )
        pixels[i] = dataset.image(roi, v)
        labels[int(item["stack"])] = refs[roi]
        item["row"] = str(i)
    pixels.flush()
    del pixels
    np.save(dest / "masks.npy", labels)
    table(dest / "inventory.csv", starter)
    table(dest / "train.csv", training)
    check(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    build(p.parse_args().out)
