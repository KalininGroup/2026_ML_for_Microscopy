"""Image I/O for microscopy data.

The challenge format is unknown until release day, so this module handles the
common ones without guessing: TIFF (single, RGB, stack), PNG/JPEG/BMP, and
.npy arrays. Everything is returned as float32 in [0, 1] by default.

Deliberate rule: when a 3-D array is ambiguous (RGB image vs Z-stack vs
time-series), raise with a clear message instead of silently picking an axis.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".npy")


# ------------------------------------------------------------------- reading
def load_array(path):
    """Read a file into a NumPy array, preserving dtype."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        return np.load(path)

    if suffix in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path)

    if suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        from PIL import Image
        return np.asarray(Image.open(path))

    raise ValueError(f"unsupported image extension: {suffix!r}")


def _split_channels(array):
    """Return (array, channels) for 2-D or unambiguous 3-D input."""
    if array.ndim == 2:
        return array, 1
    if array.ndim != 3:
        raise ValueError(
            f"expected 2-D or 3-D array, got shape {array.shape}"
        )

    height, width, last = array.shape
    if last in (3, 4) and height > 8 and width > 8:
        return array[..., :3], 3

    first, h2, w2 = array.shape
    if first in (3, 4) and h2 > 8 and w2 > 8:
        return np.moveaxis(array[..., :3], 0, -1) if False else np.moveaxis(array[:3], 0, -1), 3

    raise ValueError(
        f"ambiguous 3-D array {array.shape}: looks like a stack, not an image. "
        "Use load_stack() and select a plane."
    )


def load_image(path, channel=None):
    """Load one 2-D image as float32 in [0, 1].

    ``channel`` = "red" | "green" | "blue" | None (luminance for RGB input).
    """
    array = load_array(path)
    array, channels = _split_channels(array)

    if array.dtype == np.uint8:
        image = array.astype(np.float32) / 255.0
    elif array.dtype == np.uint16:
        image = array.astype(np.float32) / 65535.0
    elif np.issubdtype(array.dtype, np.floating):
        image = array.astype(np.float32)
    else:
        image = array.astype(np.float32)

    if channels == 3:
        if channel == "red":
            image = image[..., 0]
        elif channel == "green":
            image = image[..., 1]
        elif channel == "blue":
            image = image[..., 2]
        else:
            image = (
                0.299 * image[..., 0]
                + 0.587 * image[..., 1]
                + 0.114 * image[..., 2]
            )

    return normalize(image)


def load_stack(path):
    """Load a Z/T stack as (N, H, W) float32.

    Accepts TIFF stacks and .npy arrays. Channel-first RGB is rejected with a
    hint, because a 3-plane RGB is much more likely than a 3-slice stack.
    """
    array = np.asarray(load_array(path))

    if array.ndim == 2:
        return array[None].astype(np.float32)

    if array.ndim != 3:
        raise ValueError(f"expected a 3-D stack, got shape {array.shape}")

    if array.shape[-1] in (3, 4) and array.shape[0] > 8:
        raise ValueError(
            f"{path} looks like an RGB image {array.shape}, not a stack. "
            "Use load_image() instead."
        )

    if array.dtype == np.uint8:
        stack = array.astype(np.float32) / 255.0
    elif array.dtype == np.uint16:
        stack = array.astype(np.float32) / 65535.0
    else:
        stack = array.astype(np.float32)

    return np.stack([normalize(plane) for plane in stack])


def load_mask(path, binary=True):
    """Load a mask as uint8 (binary) or int32 (instance labels)."""
    array = load_array(path)

    if array.ndim == 3:
        if array.shape[-1] in (3, 4):
            array = array[..., 0]
        elif array.shape[0] <= 4:
            array = array[0]

    if binary:
        return (array > 0).astype(np.uint8)
    return array.astype(np.int32)


# --------------------------------------------------------------- normalising
def normalize(image, low=1.0, high=99.5):
    """Percentile stretch to [0, 1].

    Percentiles, not min/max: one hot pixel should not flatten a micrograph.
    """
    x = np.asarray(image, dtype=np.float32)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.zeros_like(x, dtype=np.float32)

    lo, hi = np.percentile(finite, [low, high])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)

    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def to_gray(image, channel=None):
    """RGB -> luminance, or pass 2-D through unchanged."""
    x = np.asarray(image, dtype=np.float32)
    if x.ndim == 2:
        return x
    if channel == "red":
        return x[..., 0]
    if channel == "green":
        return x[..., 1]
    if channel == "blue":
        return x[..., 2]
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


# ------------------------------------------------------------------- writing
def save_image(path, image, bits=8):
    """Save float [0, 1] as TIFF (float32) or PNG/JPEG (8-bit)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(image, dtype=np.float32)

    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        tifffile.imwrite(path, x)
        return path

    if bits == 8:
        out = (np.clip(x, 0.0, 1.0) * 255).round().astype(np.uint8)
    else:
        out = (np.clip(x, 0.0, 1.0) * 65535).round().astype(np.uint16)

    from PIL import Image
    Image.fromarray(out).save(path)
    return path


# -------------------------------------------------------------------- folder
def list_images(folder, recursive=True):
    """Sorted list of image files in a folder."""
    folder = Path(folder)
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_folder(folder, channel=None, limit=None):
    """Load a folder of images as a stacked (N, H, W) float32 array."""
    paths = list_images(folder)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"no images found in {folder}")

    planes = [load_image(p, channel=channel) for p in paths]
    shapes = {p.shape for p in planes}
    if len(shapes) != 1:
        raise ValueError(
            f"images have different shapes {sorted(shapes)}; "
            "resize or crop them before stacking"
        )
    return np.stack(planes), paths


if __name__ == "__main__":
    from skimage.draw import disk

    rng = np.random.default_rng(0)
    image = np.clip(rng.normal(0.1, 0.03, (128, 128)), 0.0, 1.0).astype(np.float32)
    rr, cc = disk((64, 64), 12, shape=image.shape)
    image[rr, cc] = 0.9

    save_image("outputs/io_smoke.tif", image)
    save_image("outputs/io_smoke.png", image)

    for suffix in ("tif", "png"):
        path = f"outputs/io_smoke.{suffix}"
        loaded = load_image(path)
        print(suffix, loaded.shape, loaded.dtype, round(float(loaded.min()), 3),
              round(float(loaded.max()), 3))