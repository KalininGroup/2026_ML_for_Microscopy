"""Stream a remote .tar.zst from byte 0, write .mrc members into outdir, stop at a compressed-byte cap or after max_mrc files."""
import sys, os, tarfile, time, urllib.request, zstandard
url, outdir, cap, max_mrc = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
t0 = time.time()
req = urllib.request.Request(url, headers={"User-Agent": "python-client", "Range": f"bytes=0-{cap-1}"})
resp = urllib.request.urlopen(req, timeout=120)
class Counting:
    def __init__(s, r): s.r, s.n = r, 0
    def read(s, k=-1):
        b = s.r.read(k); s.n += len(b); return b
src = Counting(resp)
reader = zstandard.ZstdDecompressor().stream_reader(src, read_size=1 << 20)
n = 0
try:
    with tarfile.open(fileobj=reader, mode="r|") as tf:
        for ti in tf:
            print(f"{ti.size/1e6:12.2f} MB  {ti.name}  [compressed so far {src.n/1e6:.0f} MB, {time.time()-t0:.0f}s]", flush=True)
            if ti.isfile() and ti.name.endswith(".mrc"):
                dst = os.path.join(outdir, os.path.basename(ti.name))
                f = tf.extractfile(ti)
                with open(dst, "wb") as o:
                    while True:
                        b = f.read(1 << 22)
                        if not b: break
                        o.write(b)
                n += 1
                print("   wrote", dst, os.path.getsize(dst), flush=True)
                if n >= max_mrc: break
except Exception as e:
    print("stopped:", repr(e))
print(f"done: compressed bytes read {src.n/1e6:.1f} MB, wall {time.time()-t0:.0f}s")
