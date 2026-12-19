"""Preparing tomogram images for the placement check."""
import numpy as np
from scipy import ndimage as ndi


# --------------------------------------------------------------------------
# Placement check against the photo (vesicles)
# --------------------------------------------------------------------------
def prepare_photo(image, xp=np, nd=ndi):
    """Remove slow brightness changes and fine noise. xp/nd: numpy and
    scipy.ndimage, or cupy and cupyx.scipy.ndimage for a CUDA GPU."""
    image = xp.asarray(image).astype(np.float32)
    low, high = xp.percentile(image[::4, ::2, ::2], xp.asarray([0.05, 99.95]))
    image = xp.clip(image, low, high)  # ignore extreme voxels
    image -= nd.gaussian_filter(image, 25)
    return nd.gaussian_filter(image / image.std(), 1)
