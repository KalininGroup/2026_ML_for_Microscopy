import sys, json, itertools
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
deltas = [int(v) for v in sys.argv[2].split(",")]
meta = json.load(open(LAB + "exp6_s%d_meta.json" % seed))
parts = json.load(open(LAB + "exp6_s%d_parts.json" % seed))
px = meta["px"]; n = 1024


def flat(img):
    b = 8
    small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    bgs = ndi.median_filter(small, size=15, mode="nearest")
    bgs = ndi.gaussian_filter(bgs, 2.0, mode="nearest")
    bg = ndi.zoom(bgs, b, order=1)
    return img / bg - 1.0


def pix(variant, p):
    dx, dy = p["x"] - meta["cx"], p["y"] - meta["cy"]
    s1, s2, sw = variant
    u, v = (dy, dx) if sw else (dx, dy)
    return 0.5 * (n - 1) + s1 * u / px, 0.5 * (n - 1) + s2 * v / px   # col,row


variants = list(itertools.product((1, -1), (1, -1), (0, 1)))
imgs = {d: np.load(LAB + "exp6_s%d_d%d.npy" % (seed, d)).astype(float) for d in deltas}
# orientation: use the image with strongest response
best = None
wanted = [p for p in parts if p["wanted"]]
for d in deltas:
    c = ndi.gaussian_filter(flat(imgs[d]), 1.5)
    for vr in variants:
        vals = []
        for p in wanted:
            col, row = pix(vr, p)
            if 5 < col < n - 5 and 5 < row < n - 5:
                vals.append(c[int(round(row)), int(round(col))])
        sc = np.mean(vals)
        if best is None or abs(sc) > abs(best[0]):
            best = (sc, vr, d)
print("orientation", best)
vr = best[1]
rng = np.random.default_rng(0)
for d in deltas:
    c0 = flat(imgs[d])
    for sig in (1.5, 3.0):
        c = ndi.gaussian_filter(c0, sig)
        noise = 1.4826 * np.median(np.abs(c - np.median(c)))
        out = {}
        for pop in ("MgO cube", "ZnO rod", "Au sphere"):
            vals = []
            for p in parts:
                if p["pop"] != pop or p["d"] < 10:
                    continue
                col, row = pix(vr, p)
                if 8 < col < n - 8 and 8 < row < n - 8:
                    vals.append(c[int(round(row)), int(round(col))] / noise)
            if vals:
                out[pop] = (len(vals), round(float(np.mean(vals)), 2), round(float(np.mean(np.array(vals) < -3)), 2),
                            round(float(np.mean(np.abs(vals) > 3)), 2))
        print("delta", d, "sig", sig, "noise", round(noise, 5), out)
