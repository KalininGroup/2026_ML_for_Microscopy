"""Portable CPU interpolation. Half-pixel centers, boundary extension and fixed precision."""

import numpy as np


def interpolate(logits):
    """Match the two separable interpolation passes used by the audited CPU decoder."""
    x = np.asarray(logits, dtype=np.float32)
    if x.shape != (64, 64) or not np.isfinite(x).all():
        raise ValueError("Expected finite 64×64 patch logits")
    axis = np.clip((np.arange(1024, dtype=np.float32) + 0.5) / 16 - 0.5, 0, 63)
    lo = axis.astype(np.int32)
    hi = np.minimum(lo + 1, 63)
    fraction = axis - lo.astype(np.float32)
    for dim in (1, 0):
        w = fraction[None, :] if dim == 1 else fraction[:, None]
        # The right product rounds to float32 before the fused left multiply and add.
        left = np.take(x, lo, axis=dim).astype(np.float64)
        right = np.take(x, hi, axis=dim) * w
        x = ((1.0 - w) * left + right).astype(np.float32)
    return x


def support(scores, area):
    """Select the predicted area in rank order, with stable row-major ties."""
    if not np.isfinite(area) or not 0 <= area <= 1:
        raise ValueError("Expected a fraction between 0 and 1")
    s = np.asarray(scores)
    if not np.isfinite(s).all() or s.ndim != 2 or not s.size:
        raise ValueError("Expected a non-empty scalar map")
    n = round(s.size * float(area))
    a = s.ravel()
    if n == 0:
        return np.zeros(s.shape, dtype=bool)
    threshold = np.partition(a, len(a) - n)[len(a) - n]
    mask = a > threshold
    need = n - int(mask.sum())
    if need:
        ties = np.flatnonzero(a == threshold)
        mask[ties[:need]] = True
    if int(mask.sum()) != n:
        raise ValueError("Inconsistent support")
    return mask.reshape(s.shape)
