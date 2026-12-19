"""Prototype: outline-closing detector on tile 0 of the recorded seeds, scored against truth inside the tile."""
import importlib.util, math, pickle, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
K = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
d = pickle.load(open(LAB + "l3_seed%d.pkl" % seed, "rb"))
out, rec, tr = d["out"], d["rec"], d["particles"]
M = np.array(out["image_to_stage"])
pix = out["pixel_nm"]
x0n, y0n = d["truth"]["centre_nm"]
lo, hi = d["params"]["size_nm"]
amin, amax = d["params"]["aspect"]
img = rec[0]["data"].astype(float)
n = img.shape[0]
c0 = (n - 1) / 2.0
c = mod._flat(img, pix)
g = ndi.gaussian_filter(c, 0.9)
sig = 1.4826 * np.median(np.abs(g - np.median(g)))
mask = g < -K * sig
mask_c = ndi.binary_closing(mask, structure=np.ones((3, 3)), iterations=1)
filled = ndi.binary_fill_holes(mask_c)
holes = filled & ~mask_c
lab = label(filled)
print("seed", seed, "pix", pix, "sig", sig, "n comp", lab.max())
# truth in tile pixels
P = []
for p in tr:
    pos = np.array([p["x"] - x0n, p["y"] - y0n])
    xy = M.T @ pos / pix + c0
    P.append(xy)
P = np.array(P)
E = np.array([p["eqd"] for p in tr])
A = np.array([p["asp"] for p in tr])
inside = (P[:, 0] > 30) & (P[:, 0] < n - 30) & (P[:, 1] > 30) & (P[:, 1] < n - 30)
want = (E >= lo) & (E <= hi) & (A >= amin) & (A <= amax)
Wi = np.where(inside & want)[0]
print("truth in tile interior:", int(inside.sum()), "wanted:", len(Wi))
dets = []
for r in regionprops(lab):
    if r.area < 6:
        continue
    r0, cc0, r1, cc1 = r.bbox
    if min(r0, cc0, n - r1, n - cc1) <= 25:
        continue
    hole_area = float(holes[lab == r.label].sum())
    L = r.axis_major_length / 1.1547 * pix
    w = max(r.axis_minor_length / 1.1547 * pix, 1e-6)
    asp = max(L / w, 1.0)
    dd = math.sqrt(4 * r.area * pix * pix / math.pi)
    if asp < 2.1:
        eqd = dd if dd < 25 else 1.2407 * math.sqrt(r.area) * pix
    else:
        eqd = (1.5 * w * w * L) ** (1 / 3)
    cy, cx = r.centroid
    dets.append(dict(x=cx, y=cy, area=r.area, hole=hole_area, eqd=eqd, asp=asp, L=L, w=w, solidity=r.solidity))
print("components", len(dets))
# match all comps with true particles (any) to see size bias
tp_xy = P[inside]
from scipy.spatial import cKDTree
tree = cKDTree(P)
rows = []
for o in dets:
    dist, i = tree.query([o["x"], o["y"]])
    o["near"] = i
    o["hit"] = dist * pix <= 0.5 * E[i] + 5
    rows.append(o)
hit = [o for o in rows if o["hit"]]
print("comps hitting a true particle:", len(hit), "of", len(rows))
# size ratio for hits with filled holes vs solid
for name, sel in (("holes>0", [o for o in hit if o["hole"] > 0]), ("solid", [o for o in hit if o["hole"] == 0])):
    if sel:
        ratio = np.array([o["eqd"] / E[o["near"]] for o in sel])
        print(name, len(sel), "eqd/true pct 10/50/90", np.percentile(ratio, [10, 50, 90]).round(2))
# selection
def score(lo_f, hi_f, a_lo, a_hi, need_hole):
    sel = [o for o in rows if (lo_f * lo <= o["eqd"] <= hi_f * hi) and (a_lo * amin <= o["asp"] <= a_hi * amax)
           and (o["hole"] > 0 or not need_hole)]
    used = set()
    tp = 0
    for o in sel:
        for i in Wi:
            if i not in used and math.hypot(P[i][0] - o["x"], P[i][1] - o["y"]) * pix <= 0.5 * E[i] + 5:
                used.add(i)
                tp += 1
                break
    prec = tp / max(len(sel), 1)
    rec_ = tp / len(Wi)
    f1 = 2 * prec * rec_ / max(prec + rec_, 1e-9)
    return f1, prec, rec_, len(sel)
for nh in (False, True):
    for lo_f in (0.7, 0.85, 1.0):
        for hi_f in (1.1, 1.3):
            for a in ((1.0, 1.0), (0.7, 1.3)):
                print("need_hole", nh, "lo_f", lo_f, "hi_f", hi_f, "asp", a, "-> f1 %.3f prec %.3f rec %.3f n %d" % score(lo_f, hi_f, a[0], a[1], nh))
