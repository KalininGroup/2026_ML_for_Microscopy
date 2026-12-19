"""Load HR-AFM data in the formats you are likely to get from the BNL Box share.

Supported: .npy / .npz, .png / .jpg / .tif, and GXSM NetCDF (.nc), which is the
format used by GXSM, the SPM control software written by Percy Zahl at BNL.

Every loader returns a float32 2-D array (one frequency-shift or height image).
For 3-D stacks (several tip heights), pass `slice_index` to pick one.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
GXSM_VAR_PREFERENCE = ("FloatField", "H", "ImageData", "Topography", "df")


def _squeeze_to_2d(arr: np.ndarray, slice_index: int | None) -> np.ndarray:
    arr = np.asarray(arr)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim == 3:
        idx = slice_index if slice_index is not None else arr.shape[0] // 2
        arr = arr[idx]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got shape {arr.shape}")
    return arr.astype(np.float32)


def load_netcdf(path: Path, slice_index: int | None = None) -> np.ndarray:
    try:
        from netCDF4 import Dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install netCDF4 to read GXSM .nc files") from e
    with Dataset(path) as ds:
        names = list(ds.variables)
        chosen = next((n for n in GXSM_VAR_PREFERENCE if n in names), None)
        if chosen is None:  # fall back to the largest numeric variable
            numeric = [n for n in names if ds.variables[n].ndim >= 2]
            if not numeric:
                raise ValueError(f"No image-like variable in {path}: {names}")
            chosen = max(numeric, key=lambda n: ds.variables[n].size)
        data = ds.variables[chosen][:]
    return _squeeze_to_2d(np.ma.filled(data, np.nan), slice_index)


def label_box(rgb: np.ndarray, min_chroma: int = 60, pad: int = 2) -> tuple[int, int, int, int] | None:
    """Bounding box (r0, r1, c0, c1, exclusive ends) of the coloured text label Zahl burns into his grey crops
    (e.g. red "-33.80 A", in any corner), padded for anti-aliasing. None if the image has no coloured text."""
    a = np.asarray(rgb)[..., :3].astype(np.int16)
    col = (a.max(axis=-1) - a.min(axis=-1)) > min_chroma          # grey image => chroma ~ 0 everywhere else
    if col.sum() < 5:
        return None
    rows, cols = np.where(col)
    h, w = col.shape
    return (max(rows.min() - pad, 0), min(rows.max() + pad + 1, h),
            max(cols.min() - pad, 0), min(cols.max() + pad + 1, w))


def mask_label(gray: np.ndarray, box: tuple[int, int, int, int] | None, ring: int = 6) -> np.ndarray:
    """Fill the label box with the median of the pixels in a ring around it (box excluded)."""
    if box is None:
        return gray
    r0, r1, c0, c1 = box
    h, w = gray.shape
    R0, R1, C0, C1 = max(r0 - ring, 0), min(r1 + ring, h), max(c0 - ring, 0), min(c1 + ring, w)
    sel = np.zeros_like(gray, dtype=bool); sel[R0:R1, C0:C1] = True; sel[r0:r1, c0:c1] = False
    out = gray.copy()
    out[r0:r1, c0:c1] = np.median(gray[sel]) if sel.any() else np.median(gray)
    return out


def load_image(path: str | Path, slice_index: int | None = None, mask_text: bool = True) -> np.ndarray:
    """mask_text: blank out a coloured burned-in label in RGB images (Zahl's crops); False = old behaviour."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        return _squeeze_to_2d(np.load(path), slice_index)
    if ext == ".npz":
        with np.load(path) as z:
            key = max(z.files, key=lambda k: z[k].size)
            return _squeeze_to_2d(z[key], slice_index)
    if ext == ".nc":
        return load_netcdf(path, slice_index)
    if ext in IMAGE_EXT:
        from skimage import io as skio
        img = skio.imread(path)
        if img.ndim == 3:  # RGB(A) -> grey
            box = label_box(img) if mask_text else None
            img = mask_label(img[..., :3].mean(axis=-1), box)
        return img.astype(np.float32)
    raise ValueError(f"Unsupported file type: {path}")


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    ok = IMAGE_EXT | {".npy", ".npz", ".nc"}
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in ok)


# ---------- GXSM raw scans (from P. Zahl's original data) ----------
import re as _re
GXSM_NAME = _re.compile(r"(?P<sample>.+?)(?P<scan>\d{2,4})(?:-M)?-(?P<dir>X[pm])-(?P<chan>.+)\.nc$", _re.I)


def channel_of(name: str) -> str:
    n = name.lower()
    return "df" if "freq" in n else "current" if "tunnel" in n else "topo" if "topo" in n else n
GXSM_META_VARS = ("rangex", "rangey", "rangez", "dx", "dy", "dz", "basename", "title", "comment",
                  "dateofscan", "username")


def _chars(v) -> str:
    a = np.asarray(v)
    if a.dtype.kind == "S":
        return b"".join(a.ravel()).decode("latin-1", "replace").strip("\x00 ")
    return str(a.item()) if a.size == 1 else str(a)


def gxsm_meta(path: str | Path) -> dict:
    """Scan metadata from a GXSM .nc file: size in Angstrom, pixel size, channel, scan number, comment.
    Channel from the file name: '*-Freq.nc' = frequency shift (df), '*ITunnel.nc' = tunnelling current."""
    import xarray as xr
    path = Path(path)
    m = GXSM_NAME.match(path.name)
    out = {"file": path.name,
           "scan": int(m["scan"]) if m else None, "direction": m["dir"] if m else None,
           "channel": channel_of(m["chan"]) if m else "?"}
    with xr.open_dataset(path, decode_times=False) as ds:
        for k in GXSM_META_VARS:
            if k in ds.variables:
                out[k] = _chars(ds[k].values)
        ff = ds["FloatField"]
        out["unit"] = ff.attrs.get("unit", ff.attrs.get("units", ""))
        out["shape"] = tuple(ff.shape[-2:])
        z = np.asarray(ff.values, dtype=np.float32).reshape(-1, *ff.shape[-2:])[0]
        out["min"], out["max"] = float(np.nanmin(z)), float(np.nanmax(z))
        out["layers"] = int(np.prod(ff.shape[:-2]))
    return out


def pair_channels(folder: str | Path) -> dict[int, dict[str, Path]]:
    """Group .nc files by scan number: {421: {'df': path, 'current': path}, ...}."""
    pairs: dict[int, dict[str, Path]] = {}
    for p in sorted(Path(folder).glob("*.nc")):
        m = GXSM_NAME.match(p.name)
        if not m:
            continue
        ch = channel_of(m["chan"])
        pairs.setdefault(int(m["scan"]), {})[f"{ch}_{m['dir']}"] = p
    return pairs


def load_gxsm(path: str | Path) -> tuple[np.ndarray, dict]:
    """Image in physical units (raw FloatField x dz: Hz for df, pA for current, Angstrom for topo) + metadata."""
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as ds:
        raw = np.asarray(ds["FloatField"].values, dtype=np.float64).reshape(-1, *ds["FloatField"].shape[-2:])[0]
        dz = float(ds["dz"].values) if "dz" in ds.variables else 1.0
        meta = {"dx": float(ds["dx"].values) if "dx" in ds.variables else None, "dz": dz,
                "unit": ds["FloatField"].attrs.get("unit", "")}
    return (raw * dz).astype(np.float32), meta
