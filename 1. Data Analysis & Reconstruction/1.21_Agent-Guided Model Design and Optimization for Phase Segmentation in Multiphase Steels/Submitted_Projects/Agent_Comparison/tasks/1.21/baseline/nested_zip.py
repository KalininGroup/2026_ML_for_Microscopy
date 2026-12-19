"""List / extract from a zip stored (uncompressed) inside the Zenodo outer zip, using HTTP range requests only."""
import io, struct, sys, zipfile, requests, json
URL = "https://zenodo.org/api/records/11224127/files/Microstructure_Segmetation.zip/content"
S = requests.Session(); S.headers["User-Agent"] = "python-requests"
BYTES = [0]
def rng(a, b):
    r = S.get(URL, headers={"Range": f"bytes={a}-{b-1}"}, timeout=120); r.raise_for_status()
    BYTES[0] += len(r.content); return r.content

class Window(io.RawIOBase):
    def __init__(self, start, size, chunk=1 << 20):
        self.start, self.size, self.pos, self.chunk, self.cache = start, size, 0, chunk, {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, wh=0):
        self.pos = off if wh == 0 else self.pos + off if wh == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos); out = b""
        while n > 0:
            ci = self.pos // self.chunk
            if ci not in self.cache:
                a = ci * self.chunk
                self.cache[ci] = rng(self.start + a, self.start + min(a + self.chunk, self.size))
            o = self.pos - ci * self.chunk; piece = self.cache[ci][o:o + n]
            out += piece; self.pos += len(piece); n -= len(piece)
        return out

def open_inner(inner_name):
    from remotezip import RemoteZip
    with RemoteZip(URL, headers={"User-Agent": "python-requests"}) as z:
        zi = z.getinfo(inner_name)
    assert zi.compress_type == 0, "inner zip is compressed, cannot range into it"
    h = rng(zi.header_offset, zi.header_offset + 30)
    nlen, elen = struct.unpack("<HH", h[26:30])
    return zipfile.ZipFile(Window(zi.header_offset + 30 + nlen + elen, zi.file_size))
