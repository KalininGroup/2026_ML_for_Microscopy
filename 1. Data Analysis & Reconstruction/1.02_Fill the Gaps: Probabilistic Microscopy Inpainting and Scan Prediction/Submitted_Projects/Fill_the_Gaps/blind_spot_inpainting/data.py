"""Image loading for microscopy data (8/16/32-bit grayscale and RGB).

Pillow's ``Image.convert("L")`` is unreliable for 16-bit modes (Pillow 13
returns saturated white for ``I;16``), so 16-bit data is never converted
through ``"L"``: the raw array is read and scaled manually.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def normalize(img: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    """Per-image percentile normalisation to [0, 1], robust to hot pixels."""
    p_lo, p_hi = np.percentile(img, [lo, hi])
    span = float(p_hi - p_lo)
    if span < 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img.astype(np.float32) - p_lo) / span, 0.0, 1.0)


def load_image(path: str, channels: int = 1) -> np.ndarray:
    """Load an image as a float32 array in [0, 1] with the given channel count.

    Parameters
    ----------
    path:
        Image file (PNG or TIFF).
    channels:
        ``1`` for a single grayscale channel, ``3`` for RGB. Grayscale sources
        are repeated to three channels when ``channels == 3``; RGB sources are
        averaged to one channel when ``channels == 1``.
    """
    with Image.open(path) as im:
        mode = im.mode
        if mode in ("RGB", "RGBA"):
            arr = np.asarray(im.convert("RGB")).astype(np.float32)
        else:
            # Grayscale modes (L, I;16, I;16B, I, F, ...): read the raw array
            # and scale manually -- never convert("L"), which is broken for
            # 16-bit modes in Pillow 13.
            arr = np.asarray(im).astype(np.float32)

    if arr.ndim == 3 and arr.shape[-1] == 3 and channels == 1:
        arr = arr.mean(axis=-1)  # collapse RGB to grayscale

    arr = normalize(arr)

    if arr.ndim == 2:
        arr = arr[..., None]
    if channels == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr
