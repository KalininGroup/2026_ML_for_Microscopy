"""Remove specks from a predicted membrane mask."""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

MIN_LENGTH_NM = 300.0  # shorter pieces are more likely noise than membrane


def remove_specks(mask: np.ndarray, pixel_size_nm: float) -> np.ndarray:
    """Drop pieces whose centre line is shorter than MIN_LENGTH_NM. Never adds membrane, so no gap is hidden."""
    pieces, n = ndi.label(mask, np.ones((3, 3)))
    length_nm = np.bincount(pieces[skeletonize(mask)], minlength=n + 1) * pixel_size_nm
    keep = length_nm >= MIN_LENGTH_NM
    keep[0] = False
    return keep[pieces]
