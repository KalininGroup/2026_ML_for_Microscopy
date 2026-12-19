"""Download ONLY the 171 labelled image/mask pairs (~35 MB) from Zenodo record 11224127,
without downloading the whole 3.6 GB zip. Uses HTTP range requests.

python scripts/download_data.py            -> data/raw/{training,testing}/{input,output}/*.png
then: python scripts/make_split.py         -> data/raw/{train,val,test}/...

Where the files are inside the record (checked 15 Dec 2026):
  Microstructure_Segmetation.zip / 0_nnU_Net/nnU_Net.zip / nnU_Net/data/
      training/input  0..163.png  (SEM images)   training/output 0..163.png (masks)
      testing/input   25..31.png                 testing/output  25..31.png
Fallback if this script fails: download the full zip in a browser, unzip 0_nnU_Net/nnU_Net.zip,
and copy nnU_Net/data/ to data/raw/."""
import io
import sys
import zipfile
from pathlib import Path

import requests

URL = "https://zenodo.org/api/records/11224127/files/Microstructure_Segmetation.zip/content"
INNER = "Microstructure_Segmetation/0_nnU_Net/nnU_Net.zip"
PREFIX = "nnU_Net/data/"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (with a small read-ahead cache)."""

    def __init__(self, url, chunk=1 << 20):
        self.url, self.chunk, self.pos = url, chunk, 0
        self.s = requests.Session()
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.buf_start, self.buf = 0, b""

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.pos + n, self.size)
        if not (self.buf_start <= self.pos and end <= self.buf_start + len(self.buf)):
            stop = min(max(end, self.pos + self.chunk), self.size) - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{stop}"}, timeout=300)
            r.raise_for_status()
            self.buf_start, self.buf = self.pos, r.content
        data = self.buf[self.pos - self.buf_start:end - self.buf_start]
        self.pos += len(data)
        return data


class SubFile(io.RawIOBase):
    """A window [start, start+size) of another seekable file (a stored zip inside a zip)."""

    def __init__(self, f, start, size):
        self.f, self.start, self.size, self.pos = f, start, size, 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        self.f.seek(self.start + self.pos)
        data = self.f.read(n)
        self.pos += len(data)
        return data


def data_offset(f, info):
    """Byte offset where a stored member's data starts (after its local header)."""
    f.seek(info.header_offset)
    h = f.read(30)
    return info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")


def main(url=URL):
    outer_f = HttpFile(url)
    outer = zipfile.ZipFile(outer_f)
    info = outer.getinfo(INNER)
    if info.compress_type != zipfile.ZIP_STORED:
        sys.exit("Inner zip is compressed; use the manual fallback in the docstring.")
    inner = zipfile.ZipFile(SubFile(outer_f, data_offset(outer_f, info), info.compress_size))
    members = [m for m in inner.infolist()
               if m.filename.startswith(PREFIX) and m.filename.endswith(".png")]
    print(f"{len(members)} files, {sum(m.file_size for m in members) / 1e6:.1f} MB")
    for k, m in enumerate(members, 1):
        dest = OUT / m.filename[len(PREFIX):]
        if dest.exists() and dest.stat().st_size == m.file_size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(inner.read(m))
        if k % 25 == 0:
            print(f"  {k}/{len(members)}")
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main(*sys.argv[1:])
