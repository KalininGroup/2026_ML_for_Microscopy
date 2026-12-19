"""Read the bit-packed masks from either a fresh run or the compressed research data."""

from __future__ import annotations

import gzip
import hashlib
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from common import sha

if TYPE_CHECKING:
    from pathlib import Path


@lru_cache(maxsize=12)
def _collection(path: Path) -> np.lib.npyio.NpzFile:
    """Open a collection once, reading the selected masks on demand."""
    return np.load(path, allow_pickle=False)


def mask_bytes(folder: Path, key: str) -> bytes:
    """Return the original bit string, before any resizing or pixel counting."""
    archive = folder / "masks.npz"
    if archive.is_file():
        return _collection(archive)[key].tobytes()
    return (folder / "masks" / (key + ".bin")).read_bytes()


def prediction_hash(path: Path) -> str:
    """Compare the original arrays even if gzip compression was used for distribution."""
    if path.suffix != ".npy" or path.is_file():
        return sha(path)
    with gzip.open(path.with_suffix(".npy.gz"), "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_grids(path: Path) -> np.ndarray:
    """Load one training-library comparison, keeping its recorded row order."""
    if path.is_file():
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with gzip.open(path.with_suffix(".npy.gz"), "rb") as stream:
        return np.load(stream, allow_pickle=False)
