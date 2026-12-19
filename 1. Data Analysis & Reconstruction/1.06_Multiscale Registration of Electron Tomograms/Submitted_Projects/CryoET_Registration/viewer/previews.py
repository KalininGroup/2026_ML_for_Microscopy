"""Verify or rebuild the browser previews for G04_L15. Only NumPy is required."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parent
HASHES = json.loads((ROOT / "preview_sha256.json").read_text(encoding="ascii"))
HIGH = (68, 552, 552)
MEDIUM = (150, 1122, 1122)


def load_preview(directory, key):
    """Read a data script as bytes without executing it."""
    frame = (directory / f"TS{key}.js").read_bytes().strip()
    prefix = f"viewerData('{key}','".encode("ascii")
    if not frame.startswith(prefix) or not frame.endswith(b"');"):
        raise ValueError(f"Invalid JS wrapper for TS{key}")
    compressed = base64.b64decode(frame[len(prefix):-3], validate=True)
    shape = (10, *MEDIUM[1:]) if key.startswith("014_") else HIGH
    raw = bytearray(zlib.decompress(compressed))
    stack = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    for axis in (1, 0):
        stack.cumsum(axis=axis, out=stack, dtype=np.uint8)
    return stack


def check(key, stack):
    digest = hashlib.sha256(stack).hexdigest()
    if digest != HASHES[key]:
        raise ValueError(f"Wrong voxel digest for TS{key}")
    print(f"TS{key}  {digest}  OK")


def write_preview(directory, key, stack):
    """Store differences along Z then Y, preserving all eight bits."""
    check(key, stack)
    delta = stack.copy()
    delta[1:] -= delta[:-1]
    delta[:, 1:] -= delta[:, :-1]
    encoder = zlib.compressobj(memLevel=9, strategy=zlib.Z_HUFFMAN_ONLY)
    compressed = encoder.compress(delta) + encoder.flush()
    payload = base64.b64encode(compressed)
    path = directory / f"TS{key}.js"
    path.write_bytes(f"viewerData('{key}','".encode("ascii") + payload + b"');\n")
    if not np.array_equal(load_preview(directory, key), stack):
        raise ValueError(f"Failed write verification for TS{key}")


def rebuild(mrc_root, directory):
    """Read the extracted, native-order G04_L15 corrected_iter30 float32 files."""
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(1, 16):
        ts = f"{i:03}"
        shape, pixel = (MEDIUM, 40) if i == 14 else (HIGH, 11)
        name = f"G04_L15_ts_{ts}_{pixel}__00Apx_corrected_iter30.mrc"
        matches = list(mrc_root.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {name} under {mrc_root}")
        path = matches[0]
        with path.open("rb") as stream:
            header = stream.read(1024)
        if (struct.unpack_from("<4i", header) != (*shape[::-1], 2)
                or struct.unpack_from("<3i", header, 64) != (1, 2, 3)
                or struct.unpack_from("<i", header, 92)[0] != 0
                or path.stat().st_size != 1024 + 4 * np.prod(shape)):
            raise ValueError(f"Unexpected MRC layout in {name}")
        data = np.memmap(path, mode="r", dtype="<f4", offset=1024, shape=shape)
        step = 10 if i == 14 else shape[0]
        preview = np.empty((step, *shape[1:]), dtype=np.uint8)
        for start in range(0, shape[0], step):
            for j, plane in enumerate(data[start:start + step]):
                scaled = np.rint((plane.astype(np.float64) + 2) * 64)
                preview[j] = np.clip(scaled, 0, 255)
            key = f"014_{start // step:02}" if i == 14 else ts
            write_preview(directory, key, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mrc-root", type=Path, help="Rebuild from extracted MRC files")
    parser.add_argument("--output", type=Path, help="New directory for rebuilt chunks")
    args = parser.parse_args()
    if args.mrc_root is None:
        if args.output is not None:
            parser.error("--output requires --mrc-root")
        for key in sorted(HASHES):
            check(key, load_preview(ROOT / "data", key))
    else:
        if args.output is None or args.output.exists():
            parser.error("--output must specify a new directory when rebuilding")
        rebuild(args.mrc_root, args.output)


if __name__ == "__main__":
    main()
