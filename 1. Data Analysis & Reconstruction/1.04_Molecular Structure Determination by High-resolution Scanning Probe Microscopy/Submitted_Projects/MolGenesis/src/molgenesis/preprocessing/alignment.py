"""Drift alignment of a constant-height Δf stack (frames of one molecule at several tip heights)."""

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation


def _standardise(frame):
    f = np.asarray(frame, dtype=float)
    return (f - f.mean()) / (f.std() + 1e-12)


def center_crop(frames):
    """Crop all frames to the smallest common shape, keeping each frame centred."""
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    out = []
    for f in frames:
        y0 = (f.shape[0] - h) // 2
        x0 = (f.shape[1] - w) // 2
        out.append(np.asarray(f, dtype=float)[y0:y0 + h, x0:x0 + w])
    return np.stack(out)


def align_stack(frames, upsample=20, max_shift=None):
    """Align every frame to the first one.

    Contrast changes with tip height, so each frame is registered to its
    neighbour (where contrast is most similar) and the shifts are summed,
    rather than registering every frame to one distant reference.
    Frames must be ordered by height.

    Returns (aligned_stack, shifts) with shifts[i] = (dy, dx) applied to frame i, in pixels.
    """
    stack = center_crop(frames)
    shifts = np.zeros((len(stack), 2))
    for i in range(1, len(stack)):
        step, _, _ = phase_cross_correlation(
            _standardise(stack[i - 1]), _standardise(stack[i]),
            upsample_factor=upsample, normalization=None,
        )
        if max_shift is not None and np.hypot(*step) > max_shift:
            step = np.zeros(2)  # implausible jump: likely contrast change, not drift
        shifts[i] = shifts[i - 1] + step

    aligned = np.stack([
        ndimage.shift(f, s, order=3, mode="nearest") for f, s in zip(stack, shifts)
    ])
    return aligned, shifts
