"""Read a large public HDF5 file over HTTP, fetching only the blocks h5py asks for.

Blocks are cached on disk, so a slow or dropped connection never loses progress.
"""
import io
import pathlib
import subprocess
import sys
import time

URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
BLOCK = 1 << 15  # 32 KiB


class RangeFile(io.RawIOBase):
    def __init__(self, file_id, size, cache="data/blocks"):
        self.url, self.size, self.pos = URL.format(file_id), size, 0
        self.cache = pathlib.Path(cache) / file_id
        self.cache.mkdir(parents=True, exist_ok=True)
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def _block(self, i):
        path = self.cache / str(i)
        if path.exists():
            return path.read_bytes()
        lo = i * BLOCK
        hi = min(lo + BLOCK, self.size) - 1
        for attempt in range(12):
            r = subprocess.run(
                ["curl", "-sfL", "--max-time", "90", "-r", f"{lo}-{hi}", self.url],
                capture_output=True,
            )
            if r.returncode == 0 and len(r.stdout) == hi - lo + 1:
                path.write_bytes(r.stdout)
                self.fetched += len(r.stdout)
                return r.stdout
            print(f"retry block {i} ({attempt + 1})", file=sys.stderr)
            time.sleep(min(2**attempt, 30))
        raise OSError(f"could not fetch block {i}")

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        done = 0
        while done < n:
            i, off = divmod(self.pos, BLOCK)
            chunk = self._block(i)[off : off + n - done]
            buf[done : done + len(chunk)] = chunk
            done += len(chunk)
            self.pos += len(chunk)
        return done
