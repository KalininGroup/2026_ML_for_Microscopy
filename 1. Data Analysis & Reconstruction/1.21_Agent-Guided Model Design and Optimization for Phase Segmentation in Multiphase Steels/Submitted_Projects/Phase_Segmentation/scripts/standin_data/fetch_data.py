"""Download only the image/mask part of Zenodo 11224127 (131 MB, not 3.7 GB).

The record is one 3.65 GB zip; 3.24 GB of it is nnU-Net checkpoints. The
images and masks are in a single member, Microstructure_Segmetation/1_GAN/Data.zip.
This script reads the archive's index with an HTTP range request, fetches just
that member, checks its CRC, and extracts it.

    python fetch_data.py --out data          # -> data/extracted/Data/{images_256,masks_256,...}

Standard library only. Takes about 40 s on a university connection.
"""

import argparse
import io
import os
import struct
import urllib.request
import zipfile
import zlib

URL = "https://zenodo.org/api/records/11224127/files/Microstructure_Segmetation.zip/content"
MEMBER = "Microstructure_Segmetation/1_GAN/Data.zip"
TAIL = 3_000_000  # the central directory fits comfortably in the last 3 MB


def get(url, start=None, end=None):
    req = urllib.request.Request(url, headers={"User-Agent": "mh3-fetch/1.0"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read(), r.headers


class Remote(io.RawIOBase):
    """Just enough of a seekable file for zipfile to read the central directory."""

    def __init__(self, size, tail):
        self.size, self.tail, self.pos = size, tail, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        start = self.size - len(self.tail)
        if self.pos < start:
            raise OSError("read outside the fetched tail")
        chunk = self.tail[self.pos - start:self.pos - start + len(b)]
        b[:len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Total size from a 1-byte range request.
    _, h = get(URL, 0, 0)
    size = int(h["Content-Range"].rsplit("/", 1)[1])
    tail, _ = get(URL, size - TAIL, size - 1)
    info = zipfile.ZipFile(Remote(size, tail)).getinfo(MEMBER)
    print(f"archive {size/1e9:.2f} GB; fetching {MEMBER} ({info.compress_size/1e6:.0f} MB)")

    raw, _ = get(URL, info.header_offset, info.header_offset + 30 + 1024 + info.compress_size)
    if raw[:4] != b"PK\x03\x04":
        raise SystemExit("unexpected local header")
    n, m = struct.unpack("<HH", raw[26:30])
    body = raw[30 + n + m:30 + n + m + info.compress_size]
    data = body if info.compress_type == 0 else zlib.decompressobj(-15).decompress(body)
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise SystemExit("CRC mismatch: download corrupted, run again")

    path = os.path.join(args.out, "Data.zip")
    with open(path, "wb") as fh:
        fh.write(data)
    zipfile.ZipFile(path).extractall(os.path.join(args.out, "extracted"))
    print(f"ok: {path} ({len(data)/1e6:.0f} MB, CRC checked) -> {args.out}/extracted/Data/")


if __name__ == "__main__":
    main()
