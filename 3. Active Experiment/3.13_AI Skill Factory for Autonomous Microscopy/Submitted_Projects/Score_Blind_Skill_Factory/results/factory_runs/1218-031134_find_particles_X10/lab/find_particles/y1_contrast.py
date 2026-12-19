"""Seed 413 recorded tiles: contrast (SNR) at the true particle positions, by kind and size."""
import importlib.util, pickle, sys, math, collections
import numpy as np
from scipy import ndimage as ndi
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "x2_seed%d.pkl" % seed, "rb"))
out, prm = d["out"], d["params"]
lo, hi = prm["size_nm"]
amin, amax = prm["aspect"]
tiles = [r for r in d["rec"] if r["n"] >= 1024]
offs = out["tile_offsets_px"]
I2S = np.array(out["image_to_stage"])
inv = np.linalg.inv(I2S)
pix = out["pixel_nm"]
parts = d["particles"]
centre = (tiles[0]["data"].shape[0] - 1) / 2.0
flats = [mod._flat(t["data"].astype(float), pix) for t in tiles]
n = flats[0].shape[0]
rows = []
for p in parts:
    pos = np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]])
    if abs(pos[0]) > 3000 or abs(pos[1]) > 3000:
        continue
    q = inv @ pos / pix
    best = None
    for k, off in enumerate(offs):
        xy = q - np.array(off) + centre
        m = min(xy[0], xy[1], n - 1 - xy[0], n - 1 - xy[1])
        if best is None or m > best[0]:
            best = (m, k, xy)
    m, k, xy = best
    if m < 12:
        continue
    r = max(1.5, 0.35 * p["eqd"] / pix)
    yy, xx = np.mgrid[:n, :n]
    x0, y0 = int(round(xy[0])), int(round(xy[1]))
    sl = (slice(max(y0 - 20, 0), min(y0 + 21, n)), slice(max(x0 - 20, 0), min(x0 + 21, n)))
    patch = flats[k][sl]
    gy, gx = np.mgrid[sl]
    disc = (gx - xy[0]) ** 2 + (gy - xy[1]) ** 2 <= r * r
    ring = ((gx - xy[0]) ** 2 + (gy - xy[1]) ** 2 > (1.5 * r) ** 2) & ((gx - xy[0]) ** 2 + (gy - xy[1]) ** 2 <= (2.5 * r + 4) ** 2)
    c_in = float(patch[disc].mean())
    c_out = float(patch[ring].mean())
    rows.append({"kind": "".join(sorted(p["size"].keys())), "eqd": p["eqd"], "asp": p["asp"], "c": c_in - c_out, "npx": int(disc.sum()), "size": p["size"]})
sig = 1.4826 * np.median(np.abs(flats[0] - np.median(flats[0])))
print("per-pixel noise (MAD)", sig)
for kind in ("a", "d", "Ld"):
    for lo_e, hi_e in ((0, 20), (20, 40), (40, 60), (60, 90), (90, 400)):
        r = [x for x in rows if x["kind"] == kind and lo_e <= x["eqd"] < hi_e]
        if not r:
            continue
        c = np.array([x["c"] for x in r])
        npx = np.array([x["npx"] for x in r])
        snr = -c / (sig / np.sqrt(npx))
        print("kind %-2s eqd %3d-%3d n %3d  contrast pct10/50/90 %s   snr pct10/50/90 %s" % (kind, lo_e, hi_e, len(r), np.percentile(c, [10, 50, 90]).round(4), np.percentile(snr, [10, 50, 90]).round(1)))
print({k: v for k, v in list({"ex": [x["size"] for x in rows[:6]]}.items())})
