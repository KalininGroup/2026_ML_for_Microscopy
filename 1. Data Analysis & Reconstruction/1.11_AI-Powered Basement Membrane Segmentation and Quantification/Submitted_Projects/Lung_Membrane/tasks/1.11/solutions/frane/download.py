"""Download the NOMAD 1.11 data (no login). Resumable: skips files whose size already matches.
Usage: python bm111/download.py   (from bio-seg/, writes to dl_nomad/<same layout>)"""
import os, re, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
BASE = "https://nomad.physik.hu-berlin.de/backend/api/v1/uploads/NE1mfyAZTMGXYMzBg_bhCQ/raw/"
ROOT = Path(__file__).resolve().parents[1]
want = []
for line in open(ROOT / "nomad_listing.txt"):
    m = re.match(r"\s*F\s+(\d+) (.+)$", line.rstrip("\n"))
    if not m: continue
    size, p = int(m[1]), m[2]
    # nxs: only the annotated ones are needed (masks); every plain image comes from TIF
    if p.startswith(("TEM_TIF_files/", "SBFSEM TIF_Files/")) or "Basal" in p and p.startswith(("TEM_nxs", "SEM_nxs")) \
       or p.endswith((".pdf", ".jpg")):
        want.append((p, size))
def get(a):
    p, size = a; d = ROOT / "dl_nomad" / p
    if d.exists() and d.stat().st_size == size: return
    d.parent.mkdir(parents=True, exist_ok=True)
    for t in range(5):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(p), timeout=120) as r: b = r.read()
            if len(b) == size:
                d.write_bytes(b); print("ok", p, size, flush=True); return
            print("size mismatch", p, len(b), size, flush=True)
        except Exception as e: print("retry", t, p, e, flush=True)
    print("FAILED", p, flush=True)
print(len(want), "files", sum(s for _, s in want) / 1e6, "MB", flush=True)
if os.environ.get('TEM_ONLY'): want = [w for w in want if w[0].startswith('TEM_')]
with ThreadPoolExecutor(6) as ex: list(ex.map(get, want))
print("DONE", flush=True)
