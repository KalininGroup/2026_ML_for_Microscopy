"""Read an image folder into ordered frames (placeholder until the shared cleaner exists)."""

import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def frame_number(path):
    """Scan number: trailing digits of the token before '-Xp' (Au111-COR-TOAT182-Xp-... -> 182).

    Falls back to the last number in the name; that fallback picks up the 8 in
    '...FreqXLogr8' for these exports, hence the explicit rule.
    """
    stem = Path(path).stem
    tokens = stem.split("-")
    for i, t in enumerate(tokens):
        if i > 0 and t.startswith("Xp"):
            m = re.search(r"(\d+)$", tokens[i - 1])
            if m:
                return int(m.group(1))
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else 0


def load_frame(path):
    """Grey frame with burned-in red height labels replaced by the local median.

    Returns (frame, number of label pixels).
    """
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    grey = rgb.mean(axis=2)
    label = (r - np.maximum(g, b)) > 60
    label = ndimage.binary_dilation(label, iterations=2)
    if label.any():
        grey[label] = ndimage.median_filter(grey, 15)[label]
    return grey, int(label.sum())


def load_folder(folder):
    paths = sorted((p for p in Path(folder).iterdir()
                    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}), key=frame_number)
    return paths, [load_frame(p)[0] for p in paths]
