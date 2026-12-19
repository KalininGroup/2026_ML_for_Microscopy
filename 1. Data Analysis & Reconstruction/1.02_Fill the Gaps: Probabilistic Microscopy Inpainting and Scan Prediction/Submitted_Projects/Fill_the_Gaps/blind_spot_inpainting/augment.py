"""Data augmentation for blind-spot inpainting: random blanked lines and circles.

The mask is binary: ``1`` keeps the pixel, ``0`` blanks it (set to zero). No
noise is added anywhere -- the corruption is purely missing data.
"""

from __future__ import annotations

import numpy as np


def random_blank_mask(
    shape: tuple[int, int],
    rng: np.random.Generator | None = None,
    p_lines: float = 0.7,
    max_lines: int = 3,
    p_circles: float = 0.6,
    max_circles: int = 3,
    radius: tuple[int, int] = (8, 40),
) -> np.ndarray:
    """Return a binary ``(H, W)`` mask (``1`` = keep, ``0`` = blanked) with a
    random pattern of fully blanked lines and blanked circles.

    Parameters
    ----------
    shape:
        ``(height, width)`` of the image.
    rng:
        Random generator. A fresh one is used when not given.
    p_lines:
        Probability that blanked lines are added.
    max_lines:
        Maximum number of blanked lines.
    p_circles:
        Probability that blanked circles are added.
    max_circles:
        Maximum number of blanked circles.
    radius:
        ``(min, max)`` radius of the blanked circles, in pixels.
    """
    h, w = shape
    rng = rng if rng is not None else np.random.default_rng()
    mask = np.ones((h, w), dtype=np.float32)

    if rng.random() < p_lines:
        n_lines = int(rng.integers(1, max_lines + 1))
        for row in rng.choice(h, size=n_lines, replace=False):
            mask[row, :] = 0.0

    if rng.random() < p_circles:
        n_circles = int(rng.integers(1, max_circles + 1))
        yy, xx = np.mgrid[:h, :w]
        for _ in range(n_circles):
            r = int(rng.integers(radius[0], radius[1] + 1))
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
            mask[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 0.0

    return mask


def apply_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blank the pixels of ``img`` where ``mask`` is zero.

    ``img`` is ``(H, W)`` or ``(H, W, C)``; ``mask`` is ``(H, W)``.
    """
    img = np.asarray(img)
    mask = np.asarray(mask)
    if img.ndim == 2:
        return img * mask
    return img * mask[..., None]
