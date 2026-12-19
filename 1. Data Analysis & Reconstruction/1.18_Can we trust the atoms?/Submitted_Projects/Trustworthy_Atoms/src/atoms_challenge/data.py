"""Portable per-image NPZ files and an explicit grouping manifest."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

FIELDS = [
    "image_id",
    "file",
    "group_id",
    "split",
    "domain",
    "noise_level",
    "pixel_size_nm",
    "source",
]


def validate_xy(xy, image_shape):
    xy = np.asarray(xy, dtype=np.float64)
    if xy.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Coordinates must be finite (N, 2) x=column, y=row")
    h, w = image_shape
    if np.any(xy < 0) or np.any(xy[:, 0] >= w) or np.any(xy[:, 1] >= h):
        raise ValueError("Coordinates fall outside image bounds; check axes and units")
    return xy


def to_xy(points, image_shape, convention):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if convention == "row-col":
        points = points[:, ::-1]
    elif convention == "fraction-xy":
        points = points * np.array([image_shape[1], image_shape[0]])
    elif convention != "xy":
        raise ValueError(f"Unknown coordinate convention: {convention}")
    return validate_xy(points, image_shape)


def split_for_group(group_id):
    # Deterministic base-scene grouping: every noise variant follows its scene.
    return (
        "validation"
        if int(hashlib.sha256(group_id.encode()).hexdigest()[:8], 16) % 5 == 0
        else "test"
    )


def save_dataset(samples, out, metadata):
    out = Path(out)
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise FileExistsError(f"Dataset output is occupied: {out}; choose a new directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=out.parent) as temp:
        staging = Path(temp)
        _write_dataset(samples, staging, metadata)
        read_manifest(staging)
        staging.rename(out)
    return out


def _write_dataset(samples, out, metadata):
    (out / "images").mkdir()
    rows, seen = [], set()
    for sample in samples:
        sample = dict(sample)
        image = np.asarray(sample.pop("image"), dtype=np.float32)
        if image.ndim != 2 or not image.size or not np.isfinite(image).all():
            raise ValueError("Images must be non-empty, finite and two-dimensional")
        xy = validate_xy(sample.pop("xy"), image.shape)
        image_id = sample["image_id"]
        if image_id in seen or not image_id.replace("-", "").replace("_", "").isalnum():
            raise ValueError(
                "Image IDs must be unique alphanumeric / hyphen / underscore names"
            )
        seen.add(image_id)
        path = Path("images") / (image_id + ".npz")
        np.savez_compressed(out / path, image=image, xy=xy)
        rows.append({**sample, "file": path.as_posix()})
    if not rows:
        raise ValueError("No images were selected")
    with (out / "manifest.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "metadata.json").write_text(
        json.dumps({**metadata, "n_images": len(rows)}, indent=2) + "\n"
    )


def read_manifest(directory, split=None):
    directory = Path(directory)
    with (directory / "manifest.csv").open(newline="") as fh:
        reader = csv.DictReader(fh)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Manifest is missing required columns")
        rows = list(reader)
    root = directory.resolve()
    groups, ids, files = {}, set(), set()
    for row in rows:
        identity, group, file = (row[key] for key in ("image_id", "group_id", "file"))
        if not identity or not group or not file:
            raise ValueError("Manifest requires an image ID, group ID and file for each row")
        if identity in ids:
            raise ValueError(f"Duplicate manifest image ID: {identity}")
        ids.add(identity)
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError(f"Invalid manifest split for {identity}")
        if row["group_id"] in groups and groups[row["group_id"]] != row["split"]:
            raise ValueError("Group leakage: a base scene occurs in multiple splits")
        groups[row["group_id"]] = row["split"]
        candidate = (directory / row["file"]).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("Manifest file escapes dataset directory")
        if candidate in files:
            raise ValueError(f"Manifest reuses the same sample file: {file}")
        if not candidate.is_file():
            raise ValueError(f"Manifest sample file is missing: {file}")
        files.add(candidate)
    rows = [r for r in rows if split is None or r["split"] == split]
    if not rows:
        raise ValueError(f"No rows for split {split!r}")
    return rows


def read_sample(directory, row):
    with np.load(Path(directory) / row["file"], allow_pickle=False) as d:
        image = np.asarray(d["image"], dtype=float)
        if image.ndim != 2 or not image.size or not np.isfinite(image).all():
            raise ValueError(f"Invalid image in sample {row['image_id']}")
        return image, validate_xy(d["xy"], image.shape)
