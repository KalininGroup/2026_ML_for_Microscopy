"""Reading serial ED frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np

EXTENSIONS = (".tif", ".tiff")


def list_frames(folder) -> list[Path]:
    """TIFF files in a folder (not recursive), sorted by name; a single file is also accepted."""
    folder = Path(folder)
    if folder.is_file():
        return [folder]
    if not folder.is_dir():
        raise FileNotFoundError(f"folder not found: {folder}")
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith("."))


def frame_id(path) -> str:
    """Frame identifier: the file name without its extension.

    The whole stem is kept, because serial ED files often share a prefix
    (1765270321717_0-th0_raw.tiff, 1765270321717_1-th0_raw.tiff, ...).
    """
    p = Path(path)
    return p.stem if p.suffix.lower() in EXTENSIONS else p.name


def unique_ids(paths) -> list[str]:
    """frame_id for each path, with a numeric suffix where two files would collide."""
    seen: dict[str, int] = {}
    out = []
    for p in paths:
        f = frame_id(p)
        if f in seen:
            seen[f] += 1
            f = f"{f}#{seen[f]}"
        else:
            seen[f] = 0
        out.append(f)
    return out


def read_frame(path) -> np.ndarray:
    import tifffile

    im = np.asarray(tifffile.imread(str(path)))
    if im.ndim == 3:
        # (pages, y, x) is summed over pages; (y, x, channels) over channels
        im = im.sum(axis=-1) if im.shape[-1] in (3, 4) and im.shape[0] > 4 else im.sum(axis=0)
    if im.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {im.shape}")
    return im
