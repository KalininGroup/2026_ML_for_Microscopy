"""Prototype: stronger closing radius for the outline detector, scored per tile against truth (no twin)."""
import importlib.util, math, pickle, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops
from skimage.morphology import disk

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
tiles_use = [int(t) for t in sys.argv[2].split(",")]
d = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))
out, rec, tr = d["out"], d["rec"], d["particles"]
pix = out["pixel_nm"]
I2S = np.array(out["image_to_stage"])
Minv = np.linalg.inv(I2S)
x0n, y0n = d["truth"]["centre_nm"]
lo, hi = d["params"]["size_nm"]
amin, amax = d["params"]["aspect"]
elong = amax >= 2.1
E = np.array([p["eqd"] for p in tr]); A = np.array([p["asp"] for p in tr])
want = (E >= lo) & (E <= hi) & (A >= amin) & (A <= amax)
TX = np.array([[p["x"] - x0n, p["y"] - y0n] for p in tr])
TP = (Minv @ TX.T).T / pix     # truth in image px relative to centre (tile 0 frame)
offs = np.array(out["tile_offsets_px"])


def sizes(area, major, minor):
    L = major / 1.1547 * pix
    w = max(minor / 1.1547 * pix, 1e-6)
    asp = max(L / w, 1.0)
    if asp < 2.1:
        dA = math.sqrt(4 * area * pix * pix / math.pi)
        return (dA if dA < 25 else 1.2407 * math.sqrt(area) * pix), asp
    return (1.5 * w * w * L) ** (1 / 3), asp


def run(c_cache, rad, K, win):
    res = []
    for ti, (g, sig, n0) in c_cache.items():
        mask = g < -K * sig
        if rad <= 1:
            mc = ndi.binary_closing(mask, structure=np.ones((3, 3)))
        else:
            mc = ndi.binary_closing(mask, structure=disk(rad))
        filled = ndi.binary_fill_holes(mc)
        lab = label(filled)
        cen = (n0 - 1) / 2.0
        # truth for this tile in tile px (centre = cen): tile px = TP*... tile offset: q = (x-cen, y-cen)+off -> truth q
        tq = TP  # position in tile-0 frame (px rel. centre)
        tt = tq - offs[ti]       # relative to this tile's centre
        inside = (np.abs(tt[:, 0]) < cen - 60) & (np.abs(tt[:, 1]) < cen - 60)
        Wi = np.where(inside & want)[0]
        tree = cKDTree(tt)
        sel = []
        for r in regionprops(lab):
            if r.area < 6:
                continue
            r0, c0, r1, c1 = r.bbox
            if min(r0, c0, n0 - r1, n0 - c1) <= 40:
                continue
            e, a = sizes(r.area, r.axis_major_length, r.axis_minor_length)
            if not (win[0] * lo <= e <= win[1] * hi and win[2] * amin <= a <= win[3] * amax):
                continue
            cy, cx = r.centroid
            sel.append((cx - cen, cy - cen, e, a))
        used, tp = set(), 0
        for (x, y, e, a) in sel:
            for i in Wi:
                if i not in used and math.hypot(tt[i][0] - x, tt[i][1] - y) * pix <= 0.5 * E[i] + 5:
                    used.add(i); tp += 1
                    break
        res.append((len(Wi), len(sel), tp))
    nW = sum(r[0] for r in res); nS = sum(r[1] for r in res); tp = sum(r[2] for r in res)
    prec = tp / max(nS, 1); rec_ = tp / max(nW, 1)
    return nW, nS, tp, 2 * prec * rec_ / max(prec + rec_, 1e-9), prec, rec_


cache = {}
for ti in tiles_use:
    img = rec[ti]["data"].astype(float)
    c = mod._flat(img, pix)
    g = ndi.gaussian_filter(c, 0.9)
    sig = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
    cache[ti] = (g, sig, img.shape[0])
base = (0.95, 1.3, 0.7, 1.3) if elong else (0.9, 1.15, 0.85, 1.15)
print("seed", seed, "lo hi", lo, hi, "asp", amin, amax, "tiles", tiles_use)
for rad in (1, 2, 3, 4, 5):
    for K in (2.0, 2.5):
        for win in (base, (0.85, 1.3, 0.7, 1.3) if elong else (0.85, 1.2, 0.85, 1.15)):
            nW, nS, tp, f1, p_, r_ = run(cache, rad, K, win)
            print("rad %d K %.1f win %s -> W %d S %d tp %d f1 %.3f prec %.3f rec %.3f" % (rad, K, win, nW, nS, tp, f1, p_, r_), flush=True)
