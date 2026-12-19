"""Loading helpers for TIFF stacks and prediction files, plus simple overlap scores."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

PRED_RE = re.compile(r"^(?P<vol>.+?)_pred_(?P<pid>\d+)\.tiff?$", re.IGNORECASE)


def read_tiff(path: str | Path, mmap: bool = True) -> np.ndarray:
    """Read a TIFF, memory-mapped when the file layout allows it.

    Memory-mapping keeps a 512^3 float32 volume (537 MB) off the RAM until slices are touched.
    Compressed files cannot be mapped; those are read in full.
    """
    if mmap:
        try:
            return tifffile.memmap(path, mode="r")
        except (ValueError, OSError, tifffile.TiffFileError):
            pass
    return tifffile.imread(path)


def tiff_info(path: str | Path) -> dict:
    """Shape, dtype and size of a TIFF without loading the pixels."""
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        return {
            "path": str(path),
            "shape": tuple(s.shape),
            "dtype": str(s.dtype),
            "mb": Path(path).stat().st_size / 1e6,
            "compression": getattr(tf.pages[0].compression, "name", str(tf.pages[0].compression)),
        }


def group_predictions(seg_dir: str | Path) -> dict[str, list[Path]]:
    """Group `<vol>_pred_<id>.tif` files by volume name, sorted by prediction id."""
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for p in Path(seg_dir).iterdir():
        m = PRED_RE.match(p.name)
        if m:
            groups[m["vol"]].append((int(m["pid"]), p))
    return {v: [p for _, p in sorted(items)] for v, items in sorted(groups.items())}


def pred_id(path: str | Path) -> int:
    m = PRED_RE.match(Path(path).name)
    if not m:
        raise ValueError(f"not a prediction file name: {path}")
    return int(m["pid"])


def file_digest(path: str | Path, chunk: int = 1 << 22) -> str:
    """SHA-1 of the file bytes."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def find_duplicates(paths: list[Path]) -> list[list[Path]]:
    """Groups of byte-identical files.

    Some placenta volumes contain identical predictions (WL010, WL011, WL019). Duplicates
    inflate each other's consensus score, so drop them before computing agreement.
    """
    by_hash: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_hash[file_digest(p)].append(Path(p))
    return [g for g in by_hash.values() if len(g) > 1]


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two masks (anything > 0 is foreground). Two empty masks give 1.0."""
    a = np.asarray(a) > 0
    b = np.asarray(b) > 0
    denom = a.sum() + b.sum()
    return 1.0 if denom == 0 else float(2 * np.logical_and(a, b).sum() / denom)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two masks. Two empty masks give 1.0."""
    a = np.asarray(a) > 0
    b = np.asarray(b) > 0
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)
