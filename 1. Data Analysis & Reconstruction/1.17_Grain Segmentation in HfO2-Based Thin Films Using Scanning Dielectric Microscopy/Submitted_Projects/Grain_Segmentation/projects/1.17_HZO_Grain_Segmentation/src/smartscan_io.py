"""Read physical float32 values from Park SmartScan TIFFs.

Follows the organizers' SmartScan_TIFF.ipynb (header offsets from that notebook):
tag 50434 holds float32 samples, multiplied by the header data gain (offset 220);
the array is flipped vertically to match the orientation shown in XEI.
The embedded 8-bit image is only a preview. Read-only: files are never modified.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile as tf

RAW_TAG, HEADER_TAG = 50434, 50435


@dataclass(frozen=True)
class SmartScanImage:
    values: np.ndarray  # float64, physical units, display orientation (row 0 = top)
    channel: str
    unit: str
    gain: float
    scan_size_x: float
    scan_size_y: float
    scan_rate: float
    mode: str
    preview: np.ndarray  # embedded 8-bit preview


def _text(buf: bytes, start: int, end: int) -> str:
    return buf[start:end].decode("utf-16-le").split("\x00", 1)[0]


def read_smartscan(path: str | Path) -> SmartScanImage:
    with tf.TiffFile(path) as t:
        page = t.pages[0]
        raw = bytes(page.tags[RAW_TAG].value)
        header = bytes(page.tags[HEADER_TAG].value)
        preview = page.asarray()
    width, height = struct.unpack_from("<ii", header, 100)
    sx, sy = struct.unpack_from("<dd", header, 140)
    scan_rate, _ = struct.unpack_from("<dd", header, 172)
    gain = struct.unpack_from("<d", header, 220)[0]
    data = np.frombuffer(raw, dtype="<f4")
    if data.size != width * height:
        raise ValueError(f"{path}: expected {width * height} samples, found {data.size}")
    values = np.flipud(data.reshape(height, width).astype(np.float64) * gain)
    return SmartScanImage(values, _text(header, 4, 68), _text(header, 244, 260), gain, sx, sy, scan_rate, _text(header, 68, 100), preview)
