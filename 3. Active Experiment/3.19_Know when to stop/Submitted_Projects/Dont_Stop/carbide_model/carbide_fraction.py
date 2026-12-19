"""Carbide pixel fraction of a segmentation: carbide pixels / all pixels.

    from carbide_fraction import carbide_fraction
    fraction = carbide_fraction(mask)          # 0.27 means 27% of the image is carbide

Needs numpy only.
"""
import numpy as np


def carbide_fraction(mask, threshold=0.5):
    """Share of the pixels that are carbide, from 0 to 1.

    Parameters
    ----------
    mask : 2D array
        Either a binary mask (True/False, 0/1 or 0/255; everything above 0 is carbide),
        or a probability map with decimal values between 0 and 1.
    threshold : float
        Only for probability maps: pixels with at least this probability are carbide.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError(f"Expected a 2D image, got shape {mask.shape}")

    if np.issubdtype(mask.dtype, np.floating):
        if not (mask.min() >= 0 and mask.max() <= 1):  # also catches NaN
            raise ValueError("A probability map must contain only values between 0 and 1")
        carbide = mask >= threshold
    else:
        values = np.unique(mask)
        if len(values) > 2 or (len(values) == 2 and values[0] != 0):
            raise ValueError("A mask must contain only 0 and one other value; is this a raw image?")
        carbide = mask > 0
    return float(carbide.mean())
