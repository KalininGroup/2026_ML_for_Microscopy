"""Prototype: reject rod candidates that lie inside a strong-rimmed compact filled object (cube fragments)."""
import importlib.util, math, pickle, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import label, regionprops

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = 238
d = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))
out, rec, tr = d["out"], d["rec"], d["particles"]
pix = out["pixel_nm"]
I2S = np.array(out["image_to_stage"]); Minv = np.linalg.inv(I2S)
x0n, y0n = d["truth"]["centre_nm"]
lo, hi = d["params"]["size_nm"]; amin, amax = d["params"]["aspect"]
E = np.array([p["eqd"] for p in tr]); A = np.array([p["asp"] for p in tr])
want = (E >= lo) & (E <= hi) & (A >= amin) & (A <= amax)
TP = (Minv @ np.array([[p["x"] - x0n, p["y"] - y0n] for p in tr]).T).T / pix
offs = np.array(out["tile_offsets_px"])
rad = 3
yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
st3 = (xx * xx + yy * yy) <= rad * rad + 0.5


def disc(r):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r + 0.5


cache = {}
for ti in (0, 4):
    img = rec[ti]["data"].astype(float)
    c = mod._flat(img, pix)
    g = ndi.gaussian_filter(c, 0.9)
    sig = 1.4826 * np.median(np.abs(g - np.median(g)))
    cache[ti] = (g / sig, img.shape[0])


def evaluate(Kown, Rown, own_min_nm, own_asp):
    res = []
    for ti, (gs, n0) in cache.items():
        cen = (n0 - 1) / 2.0
        mask = ndi.binary_fill_holes(ndi.binary_closing(gs < -2.5, structure=st3))
        lab = label(mask)
        own = np.zeros_like(mask)
        if Kown:
            strong = gs < -Kown
            big = ndi.binary_fill_holes(ndi.binary_closing(strong, structure=disc(Rown)))
            bl = label(big)
            for r in regionprops(bl):
                dA = math.sqrt(4 * r.area * pix * pix / math.pi)
                L = r.axis_major_length; w = max(r.axis_minor_length, 1e-6)
                if dA >= own_min_nm and L / w < own_asp and r.solidity > 0.8:
                    own[bl == r.label] = True
        tt = TP - offs[ti]
        inside = (np.abs(tt[:, 0]) < cen - 60) & (np.abs(tt[:, 1]) < cen - 60)
        Wi = np.where(inside & want)[0]
        sel = []
        nrej = 0
        for r in regionprops(lab):
            if r.area < 6:
                continue
            r0, c0, r1, c1 = r.bbox
            if min(r0, c0, n0 - r1, n0 - c1) <= 40:
                continue
            L = r.axis_major_length / 1.1547 * pix; w = max(r.axis_minor_length / 1.1547 * pix, 1e-6)
            a = max(L / w, 1.0)
            e = (1.5 * w * w * L) ** (1 / 3) if a >= 2.1 else 0
            if not (0.95 * lo <= e <= 1.3 * hi and 0.7 * amin <= a <= 1.3 * amax):
                continue
            cy, cx = r.centroid
            if Kown and own[int(cy), int(cx)]:
                nrej += 1
                continue
            sel.append((cx - cen, cy - cen))
        used, tp = set(), 0
        for (x, y) in sel:
            for i in Wi:
                if i not in used and math.hypot(tt[i][0] - x, tt[i][1] - y) * pix <= 0.5 * E[i] + 5:
                    used.add(i); tp += 1
                    break
        res.append((len(Wi), len(sel), tp, nrej))
    nW = sum(r[0] for r in res); nS = sum(r[1] for r in res); tp = sum(r[2] for r in res); nr = sum(r[3] for r in res)
    p_ = tp / max(nS, 1); r_ = tp / nW
    return nW, nS, tp, nr, 2 * p_ * r_ / max(p_ + r_, 1e-9), p_, r_


print("baseline", evaluate(0, 0, 0, 0))
for Kown in (4.0, 6.0, 8.0):
    for Rown in (4, 6, 8):
        for own_min in (20.0, 25.0):
            print("Kown", Kown, "Rown", Rown, "own_min", own_min, "->", tuple(round(v, 3) for v in evaluate(Kown, Rown, own_min, 1.8)), flush=True)
