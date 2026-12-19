"""Load the DP800 split and image-mask pairs (T1).

Layout, made by scripts/standin_data/ (see its README):
    $MH3_DATA/processed/images/<id>.png   grayscale SEM image
    $MH3_DATA/processed/masks/<id>.png    labels 0 ferrite, 1 martensite, 255 ignore
Split files are in data/splits/; split_v2.json is the current one.
"""

import json
import os

import numpy as np
from PIL import Image

from mh3.labels import FERRITE, IGNORE, MARTENSITE


def data_root():
    return os.environ.get("MH3_DATA", "data")


def load_split(path):
    """{"train", "val", "test"} -> list of str ids. Raises if an id is in two splits."""
    with open(path) as fh:
        split = json.load(fh)
    split = {k: [str(i) for i in split[k]] for k in ("train", "val", "test")}
    seen = {}
    for name, ids in split.items():
        for sid in ids:
            if sid in seen:
                raise ValueError(f"{path}: id {sid} is in both {seen[sid]} and {name}")
            seen[sid] = name
    return split


def load_pair(sample_id):
    """(image, mask) as uint8 arrays of the same shape. Raises on a size or label mismatch."""
    root = os.path.join(data_root(), "processed")
    image = np.array(Image.open(os.path.join(root, "images", f"{sample_id}.png")).convert("L"))
    mask = np.array(Image.open(os.path.join(root, "masks", f"{sample_id}.png")))
    if image.shape != mask.shape:
        raise ValueError(f"{sample_id}: image {image.shape} vs mask {mask.shape}")
    bad = set(np.unique(mask).tolist()) - {FERRITE, MARTENSITE, IGNORE}
    if bad:
        raise ValueError(f"{sample_id}: mask has values {sorted(bad)} outside {{0, 1, 255}}")
    return image, mask
