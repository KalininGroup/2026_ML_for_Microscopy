"""Image-based features of one placenta prediction: does the label agree with the edges and texture of the image?

Moved from notebooks/sam/05_placenta_texture_contrast, which explains and illustrates them. Nothing here reads the
ground truth or the other predictions. Both are ratios, and about 1 means no link to the image.
- `edge`, the quality score: grey-level change on the predicted boundary / the same after moving the boundary by SHIFT voxels,
- `texture_ratio`, a warning only: texture of the predicted tissue / texture of the predicted background, away from the boundary.
  Not a score: it goes up when a mask is too large (scripts/placenta_damage_test.py). At 1 or below, the predicted
  tissue is no more textured than the background, and a person should look.

    tex, grad = texture(image), gradient(image)
    feats = image_features(tex, grad, mask)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FEATURES = ["edge"]  # what the score uses
TEXTURE_WARNING = 1.0  # a texture ratio at or below this is worth a look

WINDOW = 7  # side of the texture window, in voxels
BAND = 4  # voxels left out on each side of the boundary for the texture
SMOOTH = 2  # smoothing of the image before the gradient, in voxels
SHIFT = 8  # how far the boundary is moved, in voxels


def texture(image: np.ndarray) -> np.ndarray:
    """Local standard deviation of the grey values, in a WINDOW x WINDOW square of each z slice."""
    size = (0, WINDOW, WINDOW)
    mean = ndi.uniform_filter(image, size)
    return np.sqrt(np.clip(ndi.uniform_filter(image**2, size) - mean**2, 0, None))


def gradient(image: np.ndarray) -> np.ndarray:
    """Strength of the grey-level change at each voxel, within each z slice."""
    return ndi.gaussian_gradient_magnitude(image, SMOOTH, axes=(1, 2))


def texture_ratio(tex: np.ndarray, mask: np.ndarray) -> float:
    """NaN when one side is empty."""
    size = (1, 2 * BAND + 1, 2 * BAND + 1)
    used = ndi.maximum_filter(mask, size) == ndi.minimum_filter(mask, size)
    tissue, background = tex[mask & used], tex[~mask & used]
    return float(tissue.mean() / background.mean()) if tissue.size and background.size else np.nan


def edge_score(grad: np.ndarray, mask: np.ndarray) -> float:
    """NaN when the mask has no boundary."""
    edge = np.zeros_like(mask)
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    edge[:, :, 1:] |= mask[:, :, 1:] != mask[:, :, :-1]
    if not edge.any():
        return np.nan
    moves = [(SHIFT, 0), (-SHIFT, 0), (0, SHIFT), (0, -SHIFT)]
    return float(grad[edge].mean() / np.mean([grad[np.roll(edge, m, axis=(1, 2))].mean() for m in moves]))


def image_features(tex: np.ndarray, grad: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    return {"edge": edge_score(grad, mask), "texture_ratio": texture_ratio(tex, mask)}
