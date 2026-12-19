"""Keep the measuring frame out of clipping.

WHY: at several challenges' own brightness and contrast, live frames clip at 65535 (ASIC M1 to M3 at an 8 um view:
the dielectric between tracks is flat white). A clipped edge has no halfway point, so every edge position on it is
a guess. Each retry costs one write and one frame; autoContrast/autoBrightness are locked in scored runs.
"""

from __future__ import annotations

import numpy as np

from microscopy.outage import keep_trying

MAX_CLIPPED = 0.002  # share of pixels at either end of the range
TRIES = 4


def clipped(img: np.ndarray) -> tuple[float, float]:
    """(share at the bottom, share at the top) of the 16-bit range."""
    a = np.asarray(img)
    return float(np.mean(a <= 0)), float(np.mean(a >= 65535))


def unclipped_frame(inst, img: np.ndarray | None = None, ro: dict | None = None) -> tuple[np.ndarray, dict]:
    """A frame with almost no clipped pixels: lower the contrast (and move the brightness away from the clipped end)
    until it fits. Starts from `img` if given, otherwise takes a frame."""
    if img is None or ro is None:
        img, ro = keep_trying(inst.acquire, "measuring frame")
    for _ in range(TRIES):
        lo, hi = clipped(img)
        if max(lo, hi) <= MAX_CLIPPED:
            break
        c = keep_trying(inst.controls, "reading contrast")
        contrast, brightness = float(c.get("contrast", 50)), float(c.get("brightness", 0))
        shift = -4.0 if hi > lo else 4.0
        new = {"contrast": max(contrast * 0.8, 1.0), "brightness": float(np.clip(brightness + shift, -50, 50))}
        keep_trying(lambda new=new: inst.set(**new), "exposure")
        img, ro = keep_trying(inst.acquire, "measuring frame")
    return img, ro
