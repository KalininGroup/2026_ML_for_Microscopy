"""Turn the bytes of an uploaded file into a 512 x 512 FluCam frame. Nothing is written to disk.

Uploads are untrusted: every failure becomes an UploadError with a message for the page.
Taken from zone_axis_finder/decode.py and src/kikuchi_align/io.py, eda.py of the project.
"""

from __future__ import annotations

import io as stdio
import struct
import warnings
from dataclasses import dataclass, field

import numpy as np

from .optics import CALIBRATION

MAX_BYTES = 40 * 1024 * 1024  # the largest supplied file (a HAADF EMI) is 33.6 MB
MAX_PIXELS = 4096 * 4096
SIDE = 512
_FLUCAM_TRAILER = b"A\x00\x03A\x00\x00\x01"  # byte pattern that directly follows the pixel block of the supplied files


class UploadError(ValueError):
    """The file cannot be used; the message is shown to the user."""


@dataclass
class Frame:
    counts: np.ndarray  # float, 512 x 512, row 0 = top
    kind: str  # "emi", "tif", "png" or "jpg"
    true_counts: bool  # False when the values are display-rescaled grey levels
    notes: list[str] = field(default_factory=list)


def flucam_emi_counts(raw: bytes) -> np.ndarray:
    """Counts of a FluCam-only EMI file.

    The EMI container is proprietary. The layout used here was established empirically: the decoded
    array correlates at 1.000000 with the TIF export of the same frame.
    """
    n_bytes = SIDE * SIDE * 4
    marker = raw.find(_FLUCAM_TRAILER, n_bytes)
    end = marker - 1  # one type byte precedes the marker
    start = end - n_bytes
    if marker < 0 or start < 0 or b"Reciprocal Space" not in raw[end:]:
        raise UploadError("This EMI file is not a FluCam diffraction frame (512 x 512, reciprocal-space calibration). "
                          "Real-space (Scanning Acquire / HAADF) EMI files are not diffraction patterns.")
    counts = np.frombuffer(raw, "<i4", n_bytes // 4, start)
    return counts.reshape(SIDE, SIDE)[::-1].copy()  # stored bottom-up


def emi_scale(raw: bytes) -> float | None:
    """Reciprocal metres per pixel stored after the pixel block, or None."""
    pos = raw.find(b"A\x00\x20\x01", raw.find(_FLUCAM_TRAILER, SIDE * SIDE * 4))
    try:
        return struct.unpack_from("<d", raw, pos + 4)[0] if pos >= 0 else None
    except struct.error:
        return None


def restore_tif_counts(tif: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Undo the per-frame scale factor of a FluCam TIF export.

    The export is int(scale * counts) with scale above 1, so every original integer stays
    distinguishable. Returns (int32 counts, scale, largest rounding residual in TIF units).
    """
    image = tif.astype(float)
    levels = np.unique(image)[1:]  # distinct values, so that the many small counts do not dominate
    scale = float(levels[0]) + 0.5
    for top in (8, 25, 80, 250, 800, 2500, np.inf):  # widen the count range step by step
        values = levels[levels < (top + 0.5) * scale]
        span = 0.5 if top == 8 else scale / min(top, values.max() / scale)
        trial = scale + np.linspace(-span, span, 801)
        phase = np.exp(2j * np.pi * values[None, :] / trial[:, None]).sum(axis=1)
        scale = float(trial[np.argmax(np.abs(phase))])
    counts = np.round((levels + 0.5) / scale)
    scale = float(levels @ counts / (counts @ counts))
    residual = float(np.abs(levels - counts * scale).max())
    restored = np.zeros(image.shape, np.int32)
    restored[image > 0] = np.round((image[image > 0] + 0.5) / scale)
    return restored, scale, residual


def _crop(image: np.ndarray, notes: list[str]) -> np.ndarray:
    """Accept 512 x 512, or 512 wide with the scale-bar banner below row 512 (TIF and JPG exports)."""
    if image.ndim == 3:  # colour export: the FluCam frames are grey, so take the mean
        image = image[..., :3].astype(float).mean(axis=2)
    if image.ndim != 2:
        raise UploadError("The image has an unexpected layout (not a single grey or colour image).")
    rows, cols = image.shape
    if cols != SIDE or rows < SIDE:
        raise UploadError(f"The image is {cols} x {rows} px. The calibration holds only for 512 x 512 FluCam frames "
                          "(512 x 533 exports with the scale bar are accepted). Do not resize or crop the frame.")
    if rows > SIDE:
        notes.append(f"Rows below 512 ({rows - SIDE} rows, the scale-bar banner) were dropped.")
    return image[:SIDE]


def _tif(data: bytes, notes: list[str]) -> tuple[np.ndarray, bool]:
    import tifffile

    with tifffile.TiffFile(stdio.BytesIO(data)) as tif:
        if not tif.pages:
            raise UploadError("The TIF file holds no image.")
        page = tif.pages[0]
        if int(np.prod(page.shape)) > MAX_PIXELS * 4:
            raise UploadError("The TIF image is too large.")
        image = page.asarray()
    image = _crop(np.asarray(image), notes)
    if np.issubdtype(image.dtype, np.integer) and image.max() > 0:
        restored, scale, residual = restore_tif_counts(image.astype(np.int64))
        if residual <= 0.5 * scale:
            notes.append(f"TIF export rescaled the counts by {scale:.3f}; the original integer counts were restored.")
            return restored.astype(float), True
    notes.append("The TIF values are not an integer multiple of counts; they were used as display grey levels.")
    return image.astype(float), False


def _picture(data: bytes, notes: list[str]) -> np.ndarray:
    from PIL import Image

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(stdio.BytesIO(data)) as im:
            if im.width * im.height > MAX_PIXELS:
                raise UploadError("The image is too large.")
            if im.mode in ("I;16", "I;16B", "I", "F"):
                image = np.asarray(im, dtype=float)
            else:
                image = np.asarray(im.convert("RGB" if im.mode not in ("L", "LA") else "L"), dtype=float)
    return _crop(image, notes)


def decode(name: str, data: bytes) -> Frame:
    """Decode an upload by its content (the file name only decides for EMI, which has no magic number)."""
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise UploadError(f"The file is larger than {MAX_BYTES // 2**20} MB.")
    notes: list[str] = []
    lower = (name or "").lower()
    if lower.endswith(".cif"):
        raise UploadError("This is a CIF file. Load it under 'Theory', not under 'Measured pattern'.")
    try:
        if data[:4] in (b"II*\x00", b"MM\x00*"):
            counts, true_counts = _tif(data, notes)
            kind = "tif"
        elif data[:8] == b"\x89PNG\r\n\x1a\n":
            counts, true_counts, kind = _picture(data, notes), False, "png"
        elif data[:3] == b"\xff\xd8\xff":
            counts, true_counts, kind = _picture(data, notes), False, "jpg"
        elif lower.endswith(".emi"):
            counts, true_counts, kind = flucam_emi_counts(data).astype(float), True, "emi"
            scale = emi_scale(data)
            if scale is not None and abs(scale * 1e-9 - CALIBRATION) > 0.004:
                notes.append(f"The EMI file stores {scale * 1e-9:.4f} 1/nm per px; the calibration assumes {CALIBRATION:.4f}. "
                             "The camera length may differ, so the tilts would be scaled wrongly.")
        else:
            raise UploadError("Unsupported file type. Use a FluCam .emi file (best), its .tif export, or a .png/.jpg of the frame.")
    except UploadError:
        raise
    except Exception as error:  # corrupt or hostile file: report, never show a stack trace
        raise UploadError(f"The file could not be read as {lower.rsplit('.', 1)[-1] if '.' in lower else 'an image'} "
                          f"({type(error).__name__}).") from None
    if not true_counts:
        notes.append("Display-rescaled input: grey levels are not detector counts, so the HAADF check is skipped "
                     "and the result is less reliable than from the EMI file.")
    if kind != "emi":  # any other file may have passed through software that turns pictures
        notes.append("Only the EMI file is certain to show the frame as the detector stored it. If this picture was turned or mirrored "
                     "by other software, Δα and Δβ point in a wrong direction, and the program cannot notice a turn by 180°.")
    if not np.isfinite(counts).all() or counts.max() <= counts.min():
        raise UploadError("The image is blank or contains invalid values.")
    return Frame(np.ascontiguousarray(counts, dtype=float), kind, true_counts, notes)
