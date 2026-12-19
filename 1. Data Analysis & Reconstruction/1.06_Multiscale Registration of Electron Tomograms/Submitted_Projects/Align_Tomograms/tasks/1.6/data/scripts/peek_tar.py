"""Range-read the head of a remote .tar.zst/.tar.xz and print the tar member headers reachable in that many bytes."""
import sys, io, lzma, tarfile, urllib.request, zstandard
url, nbytes = sys.argv[1], int(sys.argv[2])
req = urllib.request.Request(url, headers={"User-Agent": "python-client", "Range": f"bytes=0-{nbytes-1}"})
raw = urllib.request.urlopen(req, timeout=120).read()
print("fetched", len(raw), "bytes; magic", raw[:6].hex())
out = bytearray()
try:
    if url.split("/content")[0].endswith(".zst"):
        d = zstandard.ZstdDecompressor().decompressobj()
        for i in range(0, len(raw), 1 << 20):
            out += d.decompress(raw[i:i + (1 << 20)])
    else:
        d = lzma.LZMADecompressor()
        for i in range(0, len(raw), 1 << 20):
            out += d.decompress(raw[i:i + (1 << 20)])
except Exception as e:
    print("decompress stopped:", repr(e))
print("decompressed", len(out), "bytes")
pos = 0
while pos + 512 <= len(out):
    blk = bytes(out[pos:pos + 512])
    if blk == b"\0" * 512: break
    try:
        ti = tarfile.TarInfo.frombuf(blk, "utf-8", "surrogateescape")
    except Exception as e:
        print("header parse stop:", repr(e)); break
    print(f"  {ti.type!r} {ti.size/1e6:12.2f} MB  {ti.name}")
    if ti.name.endswith((".mrc", ".rec")) and pos + 512 + 1024 <= len(out):
        import numpy as np
        h = bytes(out[pos + 512:pos + 512 + 1024])
        nx, ny, nz, mode = np.frombuffer(h[:16], "<i4")
        cella = np.frombuffer(h[40:52], "<f4")
        print(f"     MRC nx,ny,nz={nx},{ny},{nz} mode={mode} cell(A)={cella.tolist()} voxel(A)={(cella/np.array([nx,ny,nz])).tolist()}")
    pos += 512 + ((ti.size + 511) // 512) * 512
print("next header would be at decompressed offset", pos)
