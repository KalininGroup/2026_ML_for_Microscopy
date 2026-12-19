"""Reading micrographs (NeXus .nxs and TIFF) together with their physical pixel size.

The pixel size differs from file to file in this data set (2.5 to 25.7 nm in the TEM images), so it is
always read from the file itself. When a file carries no usable calibration, ``px_nm`` is ``None`` and the
caller has to ask the user; nothing is ever measured on a guessed scale.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ANNOT_RE = re.compile(r"[ _\-]*(basal+a?mina|mask|annot(ation)?)$", re.IGNORECASE)
IMAGE_EXT = (".nxs", ".tif", ".tiff", ".png", ".jpg", ".jpeg")
_UNIT_NM = {"nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3, "micron": 1e3, "mm": 1e6, "m": 1e9,
            "a": 0.1, "å": 0.1, "angstrom": 0.1}


@dataclass
class EMImage:
    data: np.ndarray                    # 2-D uint8, the micrograph without any annotation colour
    px_nm: float | None                 # nanometres per pixel, None if the file has no calibration
    path: str
    name: str
    mask: np.ndarray | None = None      # annotation that came with the file (bool), if any
    notes: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.data.shape

    def fov_um(self):
        if not self.px_nm:
            return None
        return self.data.shape[1] * self.px_nm / 1e3, self.data.shape[0] * self.px_nm / 1e3


def _text(v):
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray) and v.shape == ():
        return _text(v[()])
    return v


def _to_uint8(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, (0.1, 99.9))
    return np.clip((a - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)


def stem_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def base_stem(path: str) -> str:
    """File stem without an annotation suffix (``Os80_IIb_05_Basallamina`` -> ``Os80_IIb_05``)."""
    return ANNOT_RE.sub("", stem_of(path))


def is_annotated_name(path: str) -> bool:
    return bool(ANNOT_RE.search(stem_of(path)))


def find_companion(path: str) -> str | None:
    """The un-annotated micrograph that belongs to an annotated file, if it sits in the same folder."""
    if not is_annotated_name(path):
        return None
    folder = os.path.dirname(path) or "."
    want = re.sub(r"[ _]", "", base_stem(path)).lower()
    for f in sorted(os.listdir(folder)):
        full = os.path.join(folder, f)
        if full == path or not f.lower().endswith(IMAGE_EXT) or is_annotated_name(f):
            continue
        if re.sub(r"[ _]", "", stem_of(f)).lower() == want:
            return full
    return None


def find_annotation(path: str) -> str | None:
    """An annotated sibling of a raw micrograph (same stem plus ``_Basallamina`` or similar)."""
    if is_annotated_name(path):
        return path
    folder = os.path.dirname(path) or "."
    want = re.sub(r"[ _]", "", stem_of(path)).lower()
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(IMAGE_EXT) and is_annotated_name(f):
            if re.sub(r"[ _]", "", base_stem(f)).lower() == want:
                return os.path.join(folder, f)
    return None


# ----------------------------------------------------------------------------------------------
# NeXus
# ----------------------------------------------------------------------------------------------
def _read_nxs(path: str):
    import h5py

    notes, meta = [], {}
    with h5py.File(path, "r") as h:
        meas = h["entry1/measurement"]
        g = meas["event1/image1/image_2d"]
        img = g["real"][()]
        px = None
        if "axis_i" in g and len(g["axis_i"]) > 1:
            ax = g["axis_i"]
            unit = str(_text(ax.attrs.get("units", "nm"))).strip().lower()
            px = float(np.diff(ax[()]).mean()) * _UNIT_NM.get(unit, 1.0)
        mask = None
        if "event2" in meas and "image1/image_2d/real" in meas["event2"]:
            mask = meas["event2/image1/image_2d/real"][()] > 0
        for key in ("sample/name", "sample/thickness", "experiment_alias"):
            if key in h["entry1"]:
                meta[key] = _text(h["entry1"][key][()])
        try:
            ctx = _text(meas["event1/image1/process/input/context"][()])
            meta["conversion"] = ctx
        except Exception:
            ctx = ""
    if isinstance(meta.get("sample/thickness"), (float, np.floating)):
        meta["section_thickness_nm"] = float(meta["sample/thickness"]) * 1e9
    return img, px, mask, notes, meta


# ----------------------------------------------------------------------------------------------
# TIFF and ordinary image files
# ----------------------------------------------------------------------------------------------
def _tiff_pixel_nm(im: Image.Image) -> tuple[float | None, tuple[int, int] | None, str]:
    """Pixel size from a TIFF: OME header first, then an ImageJ calibration, then the resolution tags."""
    tags = getattr(im, "tag_v2", {})
    desc = tags.get(270, "")
    desc = desc if isinstance(desc, str) else ""
    m = re.search(r'PhysicalSizeX="([0-9.eE+\-]+)"', desc)
    if m:
        unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', desc)
        unit = unit.group(1).lower() if unit else "um"      # the OME default unit is the micrometre
        px = float(m.group(1)) * _UNIT_NM.get(unit, 1e3)
        size = None
        sx, sy = re.search(r'SizeX="(\d+)"', desc), re.search(r'SizeY="(\d+)"', desc)
        if sx and sy:
            size = (int(sy.group(1)), int(sx.group(1)))
        return px, size, "OME header"
    xres = tags.get(282)
    try:
        xres = float(xres) if xres is not None else None
    except Exception:
        xres = None
    if xres and xres > 0:
        if "ImageJ" in desc:
            unit = re.search(r"unit=(\S+)", desc)
            unit = unit.group(1).lower() if unit else ""
            # Photoshop re-saves an ImageJ file at 72 dpi and keeps the description: not a calibration.
            if unit in _UNIT_NM and int(tags.get(296, 1)) == 1:
                return _UNIT_NM[unit] / xres, None, "ImageJ calibration"
        else:
            ru = int(tags.get(296, 2))
            if ru in (2, 3):
                px = (2.54e7 if ru == 2 else 1e7) / xres
                if px < 2000:                                   # 72 or 300 dpi are print settings, not a scale
                    return px, None, "TIFF resolution tag"
    return None, None, ""


def _read_raster(path: str):
    notes, meta = [], {}
    im = Image.open(path)
    px, ome_size, source = _tiff_pixel_nm(im)
    if source:
        meta["scale_source"] = source
    arr = np.asarray(im)
    mask = None
    if arr.ndim == 3:
        rgb = arr[..., :3].astype(np.int16)
        chroma = rgb.max(-1) - rgb.min(-1)
        if (chroma > 30).mean() > 1e-5:
            mask = chroma > 30
        grey = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
        arr = np.round(grey).astype(np.uint8) if arr.dtype == np.uint8 else grey
    arr = _to_uint8(arr)
    if ome_size and arr.shape[1] == ome_size[1] and arr.shape[0] > ome_size[0]:
        cut = arr.shape[0] - ome_size[0]
        arr = arr[: ome_size[0]]
        if mask is not None:
            mask = mask[: ome_size[0]]
        notes.append(f"removed the {cut}-row data bar at the bottom")
    return arr, px, mask, notes, meta


def _read_any(path: str):
    if path.lower().endswith(".nxs"):
        return _read_nxs(path)
    return _read_raster(path)


def load_image(path: str, use_companion: bool = True) -> EMImage:
    """Load one micrograph.

    If ``path`` is an annotated file (colour drawn on the micrograph), the annotation becomes ``mask`` and,
    when the original micrograph is found next to it, the pixel data are taken from that original: the
    annotation tint otherwise leaks into every grey-value measurement.
    """
    img, px, mask, notes, meta = _read_any(path)
    img = _to_uint8(img)
    if img.ndim != 2:
        raise ValueError(f"{os.path.basename(path)}: expected a single grey image, got shape {img.shape}")
    name = stem_of(path)
    if mask is not None and use_companion:
        comp = find_companion(path)
        if comp:
            try:
                raw, raw_px, _, _, _ = _read_any(comp)
                raw = _to_uint8(raw)
                if raw.shape == img.shape:
                    img = raw
                    name = stem_of(comp)
                    notes.append(f"pixel data from the un-annotated original {os.path.basename(comp)}")
                    if px is None and raw_px:
                        px = raw_px
                        notes.append("pixel size taken from the original")
                else:
                    notes.append("original found but its size differs; measuring on the annotated copy")
            except Exception as e:                                # pragma: no cover - defensive
                notes.append(f"could not read the original ({e})")
        else:
            notes.append("no un-annotated original found: grey values inside the annotation are tinted")
    elif mask is None and use_companion:
        ann = find_annotation(path)
        if ann and ann != path:
            try:
                a_img, a_px, a_mask, _, _ = _read_any(ann)
                if a_mask is not None and a_mask.shape == img.shape:
                    mask = a_mask
                    notes.append(f"annotation loaded from {os.path.basename(ann)}")
                    if px is None and a_px:
                        px = a_px
            except Exception:                                     # pragma: no cover - defensive
                pass
    if px is not None and not (0.05 <= px <= 2000):
        notes.append(f"implausible pixel size {px:g} nm ignored")
        px = None
    if px is None:
        notes.append("no pixel size in the file")
    return EMImage(img, px, path, name, mask, notes, meta)


# ----------------------------------------------------------------------------------------------
# Stacks (SBF-SEM)
# ----------------------------------------------------------------------------------------------
def _slice_key(path: str):
    nums = re.findall(r"\d+", base_stem(path))
    return (int(nums[-1]) if nums else 0, stem_of(path))


def list_stack(folder: str) -> list[str]:
    """Raw slices of a folder in numeric order. Annotated copies are skipped (they are picked up per slice)."""
    files = [os.path.join(folder, f) for f in os.listdir(folder)
             if f.lower().endswith(IMAGE_EXT) and not is_annotated_name(f)]
    by_kind: dict[str, list[str]] = {}
    for f in files:
        by_kind.setdefault(os.path.splitext(f)[1].lower(), []).append(f)
    if not by_kind:
        return []
    best = max(by_kind.values(), key=len)
    return sorted(best, key=_slice_key)


def load_stack(paths: list[str]) -> list[EMImage]:
    imgs = [load_image(p) for p in paths]
    shapes = {im.shape for im in imgs}
    if len(shapes) > 1:
        raise ValueError(f"slices differ in size: {sorted(shapes)}")
    known = [im.px_nm for im in imgs if im.px_nm]
    if known:
        for im in imgs:
            if im.px_nm is None:
                im.px_nm = known[0]
                im.notes.append("pixel size taken from a neighbouring slice")
    return imgs
