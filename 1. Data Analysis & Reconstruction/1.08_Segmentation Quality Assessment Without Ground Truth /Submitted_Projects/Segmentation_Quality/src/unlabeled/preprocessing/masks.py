"""Reading segmentation masks into a standard form (True = labelled)."""
import numpy as np
import tifffile


def read_mask(path):
    mask = np.squeeze(tifffile.imread(path))
    if mask.ndim != 3:
        raise ValueError(f"expected a 3D volume, found shape {mask.shape}")
    return mask > 0
