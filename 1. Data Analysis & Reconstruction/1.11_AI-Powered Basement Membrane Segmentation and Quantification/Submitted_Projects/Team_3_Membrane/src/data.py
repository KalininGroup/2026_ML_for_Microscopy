"""Load the images, expert masks and pixel sizes from the dataset's NeXus files.

Each image has a clean file (<image>.nxs). Images with an expert mask have a second file (<image>_Basal*.nxs).
The expert's marking is also visible in the image inside that second file. A model could learn to find the marking
instead of the membrane, so the image is always read from the clean file and only the mask from the second one.
"""

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the HDF5 compression filters)
import numpy as np
from skimage import transform

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
NM_PER_UNIT = {"nm": 1.0, "um": 1000.0, "µm": 1000.0}


def clean_paths(modality: str, raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Map image ID to clean file. `modality` is "TEM" or "SEM"."""
    files = sorted((raw_dir / f"{modality}_nxs_files").glob("*.nxs"))
    return {p.stem: p for p in files if "_Basal" not in p.stem}


def mask_paths(modality: str, raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Map image ID to annotated file. The suffix is spelled three different ways."""
    files = sorted((raw_dir / f"{modality}_nxs_files").glob("*_Basal*.nxs"))
    return {p.stem.split("_Basal")[0]: p for p in files}


def _read(path: Path, event: int) -> np.ndarray:
    with h5py.File(path, "r") as h:
        return h[f"entry1/measurement/event{event}/image1/image_2d/real"][()]


def load_image(path: Path) -> tuple[np.ndarray, float]:
    """Return (image in [0, 1], pixel_size_nm) from a clean file."""
    assert "_Basal" not in path.stem, "read the image from the clean file"
    with h5py.File(path, "r") as h:
        axis = h["entry1/measurement/event1/image1/image_2d/axis_i"]
        unit = axis.attrs["units"]
        unit = unit.decode() if isinstance(unit, bytes) else unit
        pixel_size_nm = float(np.diff(axis[()]).mean()) * NM_PER_UNIT[unit]
    return _read(path, event=1).astype(np.float32) / 255, pixel_size_nm


def load_mask(path: Path) -> np.ndarray:
    """Return the boolean mask from an annotated file."""
    return _read(path, event=2) > 0


def rescale(array: np.ndarray, factor: float) -> np.ndarray:
    """Resize by `factor`. Boolean masks stay boolean."""
    if array.dtype == bool:
        return transform.rescale(array.astype(np.float32), factor, order=0) > 0.5
    return transform.rescale(array, factor, order=1, anti_aliasing=factor < 1).astype(np.float32)
