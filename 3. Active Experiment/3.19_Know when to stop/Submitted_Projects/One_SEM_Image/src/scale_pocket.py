"""Read individual arrays and write a binary PNG without a graphics backend."""

from __future__ import annotations

import hashlib
import io
import struct
import zlib
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import zipfile


def _blob(z: zipfile.ZipFile, hashes: dict[str, str], name: str) -> np.ndarray:
    """Check and decode a single requested array, without pickle or extraction."""
    raw = z.read(name)
    if hashlib.sha256(raw).hexdigest() != hashes[name]:
        raise ValueError(f"Damaged array {name}")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def _png(mask: np.ndarray) -> bytes:
    """Losslessly encode the exact 1024-square binary prediction as black and white."""

    def part(kind: bytes, data: bytes) -> bytes:
        """Write one PNG chunk with its length and cyclic redundancy check."""
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", 1024, 1024, 8, 0, 0, 0, 0)
    pixels = np.zeros((1024, 1025), np.uint8)
    pixels[:, 1:] = mask * 255
    return (
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", header)
        + part(b"IDAT", zlib.compress(pixels.tobytes()))
        + part(b"IEND", b"")
    )
