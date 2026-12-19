"""Read experimental files without altering intensities or geometry.

TIA notes (checked on real FEI Titan data):
* An .emi with its .ser companion is read by RosettaSciIO/HyperSpy.
* FluCam .emi files have no .ser: the image is embedded in the .emi itself, and
  RosettaSciIO returns nothing. `_read_embedded_emi` decodes that block.
* TIA stores rows bottom-up. RosettaSciIO flips .ser data; the embedded reader
  flips too, so .emi, .ser and TIA-exported .tif all share one orientation.
"""
from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import Calibration

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".emi", ".ser", ".npy"}


class ImageLoadError(RuntimeError):
    pass


@dataclass
class Pattern:
    path: Path
    data: np.ndarray                      # 2-D, original dtype and values
    metadata: dict[str, Any] = field(default_factory=dict)
    calibration: Calibration = field(default_factory=Calibration)
    annotation_rows: int = 0              # burned-in footer rows at the bottom
    warnings: list[str] = field(default_factory=list)
    is_diffraction: bool | None = None    # None = unknown

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape

    @property
    def name(self) -> str:
        return self.path.stem


def list_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """Supported files. A .ser is hidden when its .emi parent is present."""
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.glob("*")
    files = sorted(p for p in it if p.is_file() and p.suffix.lower() in EXTENSIONS)
    emi = {str(p.with_suffix("")).lower() for p in files if p.suffix.lower() == ".emi"}
    out = []
    for p in files:
        if p.suffix.lower() == ".ser":
            stem = str(p.with_suffix("")).lower()
            if stem in emi or re.sub(r"_\d+$", "", stem) in emi:
                continue
        out.append(p)
    return out


def load_pattern(path: str | Path) -> Pattern:
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext not in EXTENSIONS:
        raise ImageLoadError(f"Unsupported format: {ext}")
    try:
        if ext in (".emi", ".ser"):
            pat = _load_tia(path)
        elif ext == ".npy":
            pat = Pattern(path, np.load(path, allow_pickle=False))
        elif ext in (".tif", ".tiff"):
            pat = _load_tiff(path)
        else:
            from PIL import Image
            with Image.open(path) as im:
                info = {k: str(v)[:200] for k, v in im.info.items() if k not in ("exif", "icc_profile")}
                pat = Pattern(path, np.asarray(im.convert("RGB") if im.mode in ("P", "CMYK") else im), info)
            pat.warnings.append("8-bit image: intensities are display values, not detector counts.")
    except ImageLoadError:
        raise
    except Exception as exc:
        raise ImageLoadError(f"Could not read {path.name}: {exc}") from exc

    _to_2d(pat)
    if min(pat.data.shape) < 32:
        raise ImageLoadError(f"Image too small: {pat.data.shape}")
    if not np.isfinite(pat.data).all():
        n = int((~np.isfinite(pat.data)).sum())
        pat.warnings.append(f"{n} non-finite pixels are ignored in the analysis.")
    pat.annotation_rows = _footer_rows(pat.data)
    if pat.annotation_rows:
        pat.warnings.append(f"Burned-in footer ({pat.annotation_rows} rows) detected and excluded.")
    _classify(pat)
    d = pat.data
    pat.metadata.update(width=d.shape[1], height=d.shape[0], dtype=str(d.dtype),
                        intensity_min=float(np.nanmin(d)), intensity_max=float(np.nanmax(d)),
                        intensity_mean=float(np.nanmean(d)))
    return pat


def _to_2d(pat: Pattern) -> None:
    a = np.asarray(pat.data)
    if a.dtype == bool or a.dtype.kind not in "uif":
        raise ImageLoadError(f"Unsupported pixel type: {a.dtype}")
    if a.ndim == 3 and a.shape[-1] in (2, 3, 4):
        n = 1 if a.shape[-1] == 2 else 3
        rgb = a[..., :n].astype(np.float64)
        if n == 3 and not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
            pat.warnings.append("Colour image converted to luminance.")
            a = (rgb @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
        else:
            a = a[..., 0]
    while a.ndim > 2:
        if a.shape[0] > 1:
            pat.warnings.append(f"Stack of {a.shape[0]}: only the first frame is used.")
        a = a[0]
    if a.ndim != 2:
        raise ImageLoadError(f"Expected a 2-D image, got shape {a.shape}")
    pat.data = a


def _load_tiff(path: Path) -> Pattern:
    import tifffile
    with tifffile.TiffFile(path) as tf:
        data = tf.asarray()
        page = tf.pages[0]
        meta: dict[str, Any] = {}
        for tag in page.tags.values():
            if tag.name in ("ImageDescription", "Software", "DateTime", "Make", "Model"):
                meta[tag.name] = str(tag.value)[:500]
        if page.photometric == 0 and data.dtype.kind == "u":      # MINISWHITE
            data = np.iinfo(data.dtype).max - data
            meta["inverted"] = "white-is-zero TIFF"
        description = page.description
    pat = Pattern(path, data, meta)
    _simulation_info(pat, description)
    return pat


def _simulation_info(pat: Pattern, text: str) -> None:
    """Scale and voltage from the JSON description of the simulated TIFFs.

    The true tilt angles stored there are deliberately dropped: the analysis must not see them.
    """
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return
    if not isinstance(d, dict):
        return
    if "alpha_deg" in d or "combined_tilt_mrad" in d:
        pat.metadata.pop("ImageDescription", None)

    def number(key):
        v = d.get(key)
        return float(v) if isinstance(v, (int, float)) and v > 0 else None

    pat.calibration.voltage_kv = number("voltage_kV")
    pat.calibration.inv_nm_per_px = number("reciprocal_sampling_inv_nm")
    if pat.calibration.inv_nm_per_px:
        pat.calibration.source, pat.is_diffraction = "file metadata", True
    if d.get("pattern"):
        pat.metadata["pattern"] = str(d["pattern"])                  # LACBED: needs its own way to find the pole
    if d.get("material"):
        pat.calibration.material = str(d["material"])
        pat.metadata["kind"] = f"a {d['material']} simulation"


# ---------------------------------------------------------------- TIA files
def _load_tia(path: Path) -> Pattern:
    first_error = ""
    try:
        from rsciio.tia import file_reader
        sig = file_reader(str(path))
        if sig:
            return _from_rsciio(path, sig[0])
    except Exception as exc:       # fall back to the embedded block below
        first_error = str(exc)
    if path.suffix.lower() == ".emi":
        pat = _read_embedded_emi(path)
        if pat is not None:
            return pat
    raise ImageLoadError(f"No readable image in {path.name}. {first_error}".strip())


def _find_key(tree: Any, *names: str) -> Any:
    if isinstance(tree, dict):
        for k, v in tree.items():
            if any(str(k).lower().startswith(n) for n in names) and not isinstance(v, dict):
                return v
        for v in tree.values():
            r = _find_key(v, *names)
            if r is not None:
                return r
    return None


def _from_rsciio(path: Path, sig: dict) -> Pattern:
    om = sig.get("original_metadata") or {}
    if hasattr(om, "as_dictionary"):
        om = om.as_dictionary()
    pat = Pattern(path, np.asarray(sig["data"]), {})
    cal = pat.calibration
    volt, ht = _find_key(om, "acceleratingvoltage"), _find_key(om, "high tension")
    cal.voltage_kv = float(volt) / 1e3 if volt else (float(ht) if ht else None)
    axis = sig["axes"][-1]
    flat = str(axis.get("units") or "").replace(" ", "")
    pat.metadata["pixel_size"], pat.metadata["pixel_units"] = float(axis["scale"]), flat
    if flat in ("1/nm", "nm^-1", "nm⁻¹", "1/m", "1/Å", "1/A"):
        cal.inv_nm_per_px = float(axis["scale"]) * {"1/m": 1e-9, "1/Å": 10, "1/A": 10}.get(flat, 1.0)
        cal.source, pat.is_diffraction = "file metadata", True
    elif flat in ("m", "nm", "µm", "um", "Å", "pm"):
        pat.is_diffraction = False
    return pat


def _read_embedded_emi(path: Path) -> Pattern | None:
    """Decode the image block inside an .emi: <u32 nbytes><u32 nx><u32 ny><pixels>."""
    raw = path.read_bytes()
    n = len(raw)
    dtypes = {1: "<u1", 2: "<u2", 4: "<i4"}
    best = None
    for m in re.finditer(rb"\x22\x02\x02", raw[: 1 << 20]):
        o = m.end()
        if o + 12 > n:
            continue
        size, nx, ny = struct.unpack_from("<III", raw, o)
        if not (32 <= nx <= 16384 and 32 <= ny <= 16384):
            continue
        bpp, rem = divmod(size - 8, nx * ny)
        if rem or bpp not in dtypes or o + 4 + size > n:
            continue
        if best is None or size > best[0]:
            best = (size, nx, ny, bpp, o + 12)
    if best is None:
        return None
    size, nx, ny, bpp, start = best
    data = np.frombuffer(raw, dtypes[bpp], nx * ny, start).reshape(ny, nx)[::-1].copy()
    pat = Pattern(path, data, {"reader": "embedded EMI block (no .ser companion)"})
    tail = raw[start + size - 8:]
    # two axis records: tag 41 00 00 01 <offset f8> 41 00 20 01 <delta f8>
    m = re.search(rb"A\x00\x00\x01(.{8})A\x00\x20\x01(.{8})", tail, re.S)
    if m:
        delta = struct.unpack("<d", m.group(2))[0]
        if b"Reciprocal Space" in tail and 1e3 < delta < 1e12:
            pat.calibration.inv_nm_per_px = delta * 1e-9
            pat.calibration.source, pat.is_diffraction = "file metadata", True
            pat.metadata.update(pixel_size=delta * 1e-9, pixel_units="1/nm")
        elif 0 < delta < 1e-3:
            pat.is_diffraction = False
            pat.metadata.update(pixel_size=delta * 1e9, pixel_units="nm")
    v = re.search(rb"<AcceleratingVoltage>(\d+)<", raw)
    if v:
        pat.calibration.voltage_kv = int(v.group(1)) / 1e3
    else:
        pat.warnings.append("This file does not record the accelerating voltage: enter it to get angles.")
    return pat


# ------------------------------------------------------- annotations and type
def _footer_rows(a: np.ndarray) -> int:
    """Rows of a TIA scale-bar footer: pure black plus a little pure white at the bottom."""
    h = a.shape[0]
    if h < 64 or (a.dtype.kind not in "ui" and not 100 < np.nanmax(a) <= 255):
        return 0
    limit = h // 5
    tail = a[h - limit:]
    lo, hi = int(a.min()), int(a.max())
    slack = 8 if hi <= 255 else 0                      # JPEG compression blurs the black a little
    dark = (tail <= lo + slack).mean(axis=1) > 0.55
    two_level = ((tail <= lo + slack) | (tail > 0.5 * hi)).mean(axis=1) > 0.9
    ok = dark & two_level
    n = 0
    while n < limit and ok[limit - 1 - n]:
        n += 1
    ink = tail[limit - n:] > 0.5 * hi if n else tail[:0]
    if n < 8 or not ink.any():
        return 0
    if slack:
        # the dark border of an 8-bit pattern also looks black: the footer starts right above the
        # ink by about the same margin as below it
        rows = np.nonzero(ink.any(axis=1))[0]
        n = min(n, (n - rows[0]) + (n - 1 - rows[-1]) + 3)
        if rows[-1] - rows[0] > 0.8 * n or ink.any(axis=0).mean() > 0.6:
            return 0
    return n


def _classify(pat: Pattern) -> None:
    if pat.is_diffraction is None:
        name = pat.path.name.lower()
        if ("haadf" in name or "scanning acquire" in name) and "flucam" not in name and "ccd" not in name:
            pat.is_diffraction = False
    if pat.is_diffraction is False:
        pat.warnings.insert(0, "This looks like a REAL-SPACE image (e.g. HAADF-STEM), not a diffraction "
                               "pattern. Lines found here are not Kikuchi lines.")
