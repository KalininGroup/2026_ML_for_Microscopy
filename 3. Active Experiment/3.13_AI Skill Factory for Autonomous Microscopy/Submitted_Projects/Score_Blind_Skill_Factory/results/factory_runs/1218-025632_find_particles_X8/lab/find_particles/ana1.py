"""Offline analysis of exp1 pickles: how visible are the true wanted particles in the survey frame (dark contrast at the
true position, in units of the frame's own noise), against random positions, and which of them did the skill return."""
import pickle
import sys
import math
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    res, img, px, parts, par = D["res"], D["survey"], D["px"], D["particles"], D["params"]
    P = np.array(res["axes_matrix_P"])
    Xc = np.array(res.get("mag_offset_nm", [0, 0]))
    ox, oy = D["offset"]
    cx0, cy0 = D["truth"]["centre_nm"]
    n = img.shape[0]
    print("=== seed", seed, par, "frame", img.shape, "px", px, "n particles", len(parts))
    print("keys", list(parts[0].keys()))
    # class selection as in the grader
    def aspect(p):
        s = p["size_nm"]
        return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0
    want = [p for p in parts if par["size_nm"][0] <= p["equivalent_diameter_nm"] <= par["size_nm"][1]
            and par["aspect"][0] <= aspect(p) <= par["aspect"][1]]
    mats = {}
    for p in parts:
        mats[p.get("material", "?")] = mats.get(p.get("material", "?"), 0) + 1
    print("materials all", mats, " wanted", len(want),
          {k: sum(1 for p in want if p.get("material", "?") == k) for k in mats})

    def to_pix(x, y):
        X = np.array([x - ox - cx0, y - oy - cy0])
        q = -(1.0 / px) * (P @ (X + Xc))
        return q[0] + (n - 1) / 2.0, q[1] + (n - 1) / 2.0
    # contrast image
    sg = max(1.0, 0.2 * par["size_nm"][0] / px)
    sb = float(np.clip(0.6 * par["size_nm"][1] / px, 8, 40))
    bg = ndi.gaussian_filter(img, sb)
    g = ndi.gaussian_filter(img / np.maximum(bg, 1e-9) - 1.0, sg)
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    z = -g / mad
    print("noise mad %.4f sg %.2f px" % (mad, sg))
    # check mapping: compare dark pixels at ALL particles (all classes) vs random
    def zat(p):
        r, c = to_pix(p["x_nm"], p["y_nm"])
        r, c = int(round(r)), int(round(c))
        if r < 5 or c < 5 or r >= n - 5 or c >= n - 5:
            return None
        rad = max(1, int(0.25 * p["equivalent_diameter_nm"] / px))
        return float(z[r - rad:r + rad + 1, c - rad:c + rad + 1].max())
    zs = [(zat(p), p) for p in want]
    zs = [(a, p) for a, p in zs if a is not None]
    rng = np.random.default_rng(0)
    rz = z[20:-20, 20:-20].ravel()
    rand = rng.choice(rz, 20000)
    # null: same neighbourhood max for random positions
    mx = ndi.maximum_filter(z, size=3)
    rand = rng.choice(mx[20:-20, 20:-20].ravel(), 20000)
    zv = np.array([a for a, _ in zs])
    print("wanted particles in frame", len(zv))
    for t in (2, 3, 4, 5, 6.5, 10, 20):
        print("  z>%.1f: wanted %.2f  random %.3f   bright(-z>%.1f) wanted %.2f" % (
            t, np.mean(zv > t), np.mean(rand > t), t, np.mean([zat2 for zat2 in [0]])) if False else
            "  z>%.1f: wanted %.2f  random %.3f" % (t, np.mean(zv > t), np.mean(rand > t)))
    # by material
    for k in mats:
        v = np.array([a for a, p in zs if p.get("material", "?") == k])
        if len(v):
            print("  material %s n=%d  median z %.1f  frac z>4 %.2f  frac z>10 %.2f" % (k, len(v), np.median(v), np.mean(v > 4), np.mean(v > 10)))
    # by size bin
    ds = np.array([p["equivalent_diameter_nm"] for a, p in zs])
    for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 45), (45, 70), (70, 200)):
        s = (ds >= lo) & (ds < hi)
        if s.sum():
            print("  d %d-%d n=%d median z %.1f  frac z>4 %.2f frac z>10 %.2f" % (lo, hi, s.sum(), np.median(zv[s]), np.mean(zv[s] > 4), np.mean(zv[s] > 10)))
    # the returned list vs truth
    found = [(float(v[0]) + ox, float(v[1]) + oy) for v in res["positions_nm"]]
    hit = 0
    used = set()
    for x, y in found:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i)
                hit += 1
                break
    print("returned", len(found), "hit", hit)
    # missed wanted particles: their z distribution vs the matched ones
    zm = np.array([a for i, (a, p) in enumerate(zs) if i in used]) if used else np.array([])
    idx_all = {id(p): i for i, p in enumerate(want)}
    miss = np.array([a for (a, p) in zs if idx_all[id(p)] not in used])
    hitz = np.array([a for (a, p) in zs if idx_all[id(p)] in used])
    print("  hit z median %.1f (n=%d)   missed z median %.1f (n=%d); missed with z>6.5: %d, z>10: %d" % (
        np.median(hitz) if len(hitz) else -1, len(hitz), np.median(miss) if len(miss) else -1, len(miss),
        int(np.sum(miss > 6.5)), int(np.sum(miss > 10))))
    # print a few particle dicts
    for p in want[:2]:
        print(p)
