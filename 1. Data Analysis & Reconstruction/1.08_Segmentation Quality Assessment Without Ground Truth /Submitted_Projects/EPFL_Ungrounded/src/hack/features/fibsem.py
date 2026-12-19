"""FIB-SEM lamella images: loader for one image and its four candidate labels (T011).

Each of the 169 images comes with four labels in slots A-D: one proofread, three from models. The key that says
which slot is which (`key.csv`) is read only by `load_key`, which is for evaluation: no feature may use it.

Classes, as given by the organisers: 0 background, 1 GIS, 2 lamella, 3 crack/hole, 4 vacuum.

Images are 8-bit or 16-bit and come at pixel sizes from 19.5 to 54 nm, so the loader returns the image normalised
per image and the pixel size in nm; checks take sizes in nm and convert them with `nm_to_px`.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import tifffile

from hack.common import paths

SLOTS = ("A", "B", "C", "D")
CLASSES = {0: "background", 1: "GIS", 2: "lamella", 3: "crack", 4: "vacuum"}
BACKGROUND, GIS, LAMELLA, CRACK, VACUUM = range(5)


@dataclass(frozen=True)
class FibsemImage:
    image_id: str
    image: np.ndarray  # float32 (H, W), 1st percentile -> 0 and 99th -> 1, not clipped
    pixel_nm: float
    bit_depth: int  # 8 or 16, of the raw file
    labels: dict[str, np.ndarray] = field(repr=False)  # slot -> uint8 (H, W), values 0-4


@functools.cache
def _table() -> pd.DataFrame:
    return pd.read_csv(paths.fibsem_root() / "data.csv").set_index("image_id")


def image_ids() -> list[str]:
    """All image ids, in the order of data.csv."""
    return list(_table().index)


def normalise(img: np.ndarray, lo: float = 1, hi: float = 99) -> np.ndarray:
    """Float32 copy with the `lo` percentile at 0 and the `hi` percentile at 1.

    Not clipped: the few saturated pixels keep their values, so a check can still see them.
    """
    img = np.asarray(img, dtype=np.float32)
    p_lo, p_hi = np.percentile(img, [lo, hi])
    return ((img - np.float32(p_lo)) / np.float32(max(float(p_hi - p_lo), 1e-6))).astype(np.float32, copy=False)


def read_image(image_id: str) -> tuple[np.ndarray, float]:
    """Raw image and its pixel size in nm, from the JSON description of the TIFF."""
    with tifffile.TiffFile(paths.fibsem_path(_table().at[image_id, "image"])) as tf:
        page = tf.pages[0]
        px = json.loads(page.description)["pixel_size"]
        img = page.asarray()
    if not np.isclose(px["x"], px["y"], rtol=1e-3):
        raise ValueError(f"{image_id}: non-square pixels {px}")
    return img, px["x"] * 1e9


def read_label(image_id: str, slot: str) -> np.ndarray:
    """One candidate label, uint8 (H, W), values 0-4."""
    return tifffile.imread(paths.fibsem_path(_table().at[image_id, f"label_{slot}"])).astype(np.uint8)


def load_fibsem(image_id: str) -> FibsemImage:
    """The image (normalised per image), its pixel size in nm, and its four labels by slot.

    The four slots carry pixel-identical copies of the image (checked on all 169 in notebook 01), so slot A's is used.
    """
    raw, pixel_nm = read_image(image_id)
    labels = {s: read_label(image_id, s) for s in SLOTS}
    for s, lab in labels.items():
        if lab.shape != raw.shape:
            raise ValueError(f"{image_id} slot {s}: label {lab.shape} vs image {raw.shape}")
    return FibsemImage(image_id, normalise(raw), pixel_nm, 8 * raw.dtype.itemsize, labels)


def nm_to_px(nm: float, pixel_nm: float) -> float:
    """A length in nm as a number of pixels of this image."""
    return nm / pixel_nm


def load_key() -> pd.DataFrame:
    """For evaluation only, never for a feature: which slot holds `proofread`, `model_1`, `model_2`, `model_3`.

    Index image_id, columns A-D. Not available for the hidden test set.
    """
    return pd.read_csv(paths.fibsem_root() / "key.csv").set_index("image_id")


def key_long() -> pd.DataFrame:
    """`load_key` as one row per (image_id, slot) with a `source` column, ready to join onto a feature table."""
    k = load_key().reset_index().melt(id_vars="image_id", var_name="slot", value_name="source")
    return k.sort_values(["image_id", "slot"]).reset_index(drop=True)
