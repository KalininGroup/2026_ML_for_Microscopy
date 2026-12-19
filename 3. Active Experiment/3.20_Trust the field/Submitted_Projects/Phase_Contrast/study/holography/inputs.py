"""Read plain numerical NPY files without loading unrequested observations or code."""
import csv
import math
import os
import re
import stat
from pathlib import Path

import numpy as np

GRID = (128, 128)
PAIR = (2, *GRID)
SHAPE = (16, *PAIR)


def regular(path):
    """Reject traversal, symbolic filenames and nonregular input objects."""
    p = Path(path)
    if ".." in p.parts or p.is_symlink() or not p.is_file():
        raise ValueError("Use a regular input file without parent traversal or a linked filename.")
    return p


def array(path, shapes=None, *, max_bytes=4_300_000):
    """Accept only a C-order real numeric v1 or v2 array with one exact payload."""
    p = regular(path)
    if p.suffix != ".npy":
        raise ValueError("Expected one uncompressed .npy array.")
    with p.open("rb") as f:
        meta = os.fstat(f.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_size > max_bytes:
            raise ValueError("Invalid input size or file type.")
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError("Use NumPy file format v1 or v2.")
        if fortran or dtype.kind not in "iuf" or dtype.itemsize > 8:
            raise ValueError("Use a C-order array of real numbers without objects.")
        if len(shape) not in (2, 3, 4) or min(shape) <= 0 or (shapes and shape not in shapes):
            raise ValueError(f"Unexpected array dimensions {shape}.")
        if meta.st_size != f.tell() + math.prod(shape) * dtype.itemsize:
            raise ValueError("The numerical payload is truncated or has trailing data.")
        return np.memmap(f, mode="r", dtype=dtype, shape=shape, offset=f.tell(), order="C")


def counts(path):
    return array(path, [SHAPE])


def pair(value):
    if np.ma.isMaskedArray(value) or not isinstance(value, np.ndarray):
        raise ValueError("Each exposure pair must be an ordinary numerical array.")
    x = np.asarray(value)
    if x.shape != PAIR or x.dtype.kind not in "iuf" or x.dtype.itemsize > 8:
        raise ValueError("Each pair must be object then reference, both 128 by 128.")
    if (not np.isfinite(x).all() or x.min() < 0 or x.max() >= 2**53
            or np.any(x != np.floor(x)) or np.min(x.mean((-1, -2))) <= 0):
        raise ValueError("Expected finite nonnegative integer counts with positive channel means.")
    return x.astype(np.float64)


def stack(x):
    if np.ma.isMaskedArray(x) or not isinstance(x, np.ndarray) or x.shape != SHAPE:
        raise ValueError("Expected 16 chronological pairs in shape (16, 2, 128, 128).")
    return np.stack([pair(p) for p in x])


def phase(x):
    if (np.ma.isMaskedArray(x) or not isinstance(x, np.ndarray) or x.shape != GRID
            or x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
        raise ValueError("Simulation target must be one finite real 128 by 128 phase array.")
    return np.asarray(x, dtype=float)


def target(path):
    return phase(array(path, [GRID]))


def scenes(index):
    """Parse identifiers only. Target payloads remain unopened at this step."""
    p = regular(index)
    if p.stat().st_size > 1_000_000:
        raise ValueError("Oversized scene list.")
    if any((p.parent / s).is_symlink() for s in ("counts", "truth")):
        raise ValueError("Use regular sibling directories for counts and truth.")
    with p.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.reader(f))
    if not raw or raw[0] != ["scene_id"] or len(raw) < 2:
        raise ValueError("Expected a scene_id header and at least one row.")
    ids = []
    for row in raw[1:]:
        if len(row) != 1 or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", row[0]):
            raise ValueError("Use one plain alphanumeric identifier, underscore or dash per row.")
        ids.append(row[0])
    if len(set(x.lower() for x in ids)) != len(ids):
        raise ValueError("Repeated scene identifier.")
    return [(name, p.parent / "counts" / (name + ".npy"),
             p.parent / "truth" / (name + ".npy")) for name in ids]
