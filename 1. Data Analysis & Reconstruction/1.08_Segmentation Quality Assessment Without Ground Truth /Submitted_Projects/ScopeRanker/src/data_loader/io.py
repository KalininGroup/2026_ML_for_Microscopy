"""Format readers. Arrays are returned exactly as stored (axis order preserved)."""
from __future__ import annotations
from pathlib import Path
import numpy as np

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".npy", ".npz", ".mrc", ".rec", ".h5", ".hdf5", ".hdf"}


def read_array(path, key=None) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    ext = p.suffix.lower()
    if ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.imread(str(p))
    elif ext == ".npy":
        arr = np.load(p, allow_pickle=False)
    elif ext == ".npz":
        with np.load(p, allow_pickle=False) as z:
            arr = z[key or list(z.keys())[0]]
    elif ext in (".png", ".jpg", ".jpeg"):
        from skimage import io as skio
        arr = skio.imread(str(p))
    elif ext in (".mrc", ".rec"):
        import mrcfile
        with mrcfile.open(str(p), permissive=True) as m:
            arr = np.array(m.data)
    elif ext in (".h5", ".hdf5", ".hdf"):
        import h5py
        with h5py.File(p, "r") as f:
            if key and key in f:
                arr = f[key][()]
            else:  # volume-segmantics style: dataset named "data" if present, else the first dataset
                found = []
                f.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) else None)
                if not found:
                    raise ValueError(f"No datasets inside {p}")
                arr = f["data" if "data" in found else found[0]][()]
    else:
        raise ValueError(f"Unsupported file type: {ext} ({p})")
    return np.asarray(arr)


def read_spacing(path):
    """Best-effort voxel spacing (as stored in the file). Returns None when unavailable."""
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext in (".mrc", ".rec"):
            import mrcfile
            with mrcfile.open(str(p), permissive=True, header_only=True) as m:
                v = m.voxel_size
                return (float(v.z), float(v.y), float(v.x))
        if ext in (".tif", ".tiff"):
            import tifffile
            with tifffile.TiffFile(str(p)) as tf:
                md = tf.imagej_metadata or {}
                if "spacing" in md:
                    return (float(md["spacing"]),)
    except Exception:
        return None
    return None


def to_gray(arr: np.ndarray) -> np.ndarray:
    """Collapse an RGB(A) 2D image (H, W, 3|4) to grayscale."""
    return arr[..., :3].astype(np.float32).mean(axis=-1)


def binarize(mask: np.ndarray, label=None) -> np.ndarray:
    return (mask == label) if label is not None else (mask > 0)
