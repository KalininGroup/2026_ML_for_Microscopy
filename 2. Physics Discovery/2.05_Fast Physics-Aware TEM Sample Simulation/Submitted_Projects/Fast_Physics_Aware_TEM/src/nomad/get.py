"""Download the organisers' NOMAD patches listed in LIST (JSON: [[path, bytes], ...]): get.py LIST OUT [THREADS]. Can be repeated."""
import json, sys, time, urllib.request as u
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
B = "https://nomad.physik.hu-berlin.de/backend/api/v1/uploads/i_n2aBjSSZS7o2lFk0Q63A/raw/"
L, O = json.load(open(sys.argv[1])), Path(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
for d in {p.split("/")[0] for p, _ in L}: (O / d).mkdir(parents=True, exist_ok=True)


def one(a):
    p, size = a; f = O / p
    if f.exists() and f.stat().st_size == size: return 0
    for k in range(5):
        try:
            b = u.urlopen(B + p, timeout=120).read()
            if len(b) != size or b[:4] != b"\x89HDF": raise IOError("got %d of %d bytes" % (len(b), size))
            t = f.with_suffix(".part"); t.write_bytes(b); t.rename(f); return size
        except Exception as e: err = e; time.sleep(5 * 2 ** k)
    print("FAILED", p, err, flush=True); return -1


t0, done, bad = time.time(), 0, 0
with ThreadPoolExecutor(n) as ex:
    for i, r in enumerate(ex.map(one, L)):
        bad += r < 0; done += max(r, 0)
        if i % 200 == 199: print("%d / %d files, %.2f GB, %.0f s, failed %d" % (i + 1, len(L), done / 1e9, time.time() - t0, bad), flush=True)
print("download finished, failed", bad)
