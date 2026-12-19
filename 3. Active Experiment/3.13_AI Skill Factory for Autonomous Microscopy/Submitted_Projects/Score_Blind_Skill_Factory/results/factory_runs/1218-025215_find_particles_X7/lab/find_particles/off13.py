import sys, json
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]); deltas = [int(v) for v in sys.argv[2].split(",")]
meta = json.load(open(LAB + "exp6_s%d_meta.json" % seed))
parts = json.load(open(LAB + "exp6_s%d_parts.json" % seed))
px = meta["px"]; n = 1024


def flat(img):
    b = 8
    small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    bg = ndi.zoom(ndi.gaussian_filter(ndi.median_filter(small, size=15, mode="nearest"), 2.0), b, order=1)
    return img / bg - 1


def project(ang, shift=(0.0, 0.0)):
    a = np.deg2rad(ang); ca, sa = np.cos(a), np.sin(a)
    out = []
    for p in parts:
        dx, dy = p["x"] - meta["cx"], p["y"] - meta["cy"]
        dx, dy = ca * dx - sa * dy, sa * dx + ca * dy
        out.append((0.5 * (n - 1) + dx / px + shift[0], 0.5 * (n - 1) + dy / px + shift[1]))  # (1,1,1): col<-dy? see below
    return np.array(out)


def project2(ang):
    # variant (1,1,1): u,v = (dy,dx); col = c + u/px ; row = c + v/px
    a = np.deg2rad(ang); ca, sa = np.cos(a), np.sin(a)
    out = []
    for p in parts:
        dx, dy = p["x"] - meta["cx"], p["y"] - meta["cy"]
        dx, dy = ca * dx - sa * dy, sa * dx + ca * dy
        out.append((0.5 * (n - 1) + dx / px, 0.5 * (n - 1) + dy / px))   # row = c + v/px = dx/px ; col = c + u/px = dy/px
    return np.array(out)   # (row, col)


imgs = {d: np.load(LAB + "exp6_s%d_d%d.npy" % (seed, d)).astype(float) for d in deltas}
ref = deltas[0]
c = ndi.gaussian_filter(flat(imgs[ref]), 1.0)
sig = 1.4826 * np.median(np.abs(c - np.median(c)))
lab, nl = ndi.label(c < -6 * sig)
cen = np.array(ndi.center_of_mass(c < -6 * sig, lab, range(1, nl + 1)))
best = None
for ang in np.arange(3, 9.01, 0.25):
    P = project2(ang)
    dist = np.sqrt(((cen[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    sc = int((dist.min(1) < 3).sum())
    if best is None or sc > best[0]:
        best = (sc, ang)
print("best angle", best)
P = project2(best[1])
rows, cols = P[:, 0], P[:, 1]
for d in deltas:
    c0 = flat(imgs[d])
    c = ndi.gaussian_filter(c0, 1.5)
    noise = 1.4826 * np.median(np.abs(c - np.median(c)))
    cmin = ndi.minimum_filter(c, size=5)
    cmax = ndi.maximum_filter(c, size=5)
    res = {}
    for pop in ("MgO cube", "ZnO rod", "Au sphere"):
        for wanted in (True, False):
            sel = [i for i, p in enumerate(parts) if p["pop"] == pop and p["wanted"] == wanted and p["d"] >= 10 and 10 < rows[i] < n - 10 and 10 < cols[i] < n - 10]
            if not sel:
                continue
            v = np.array([cmin[int(round(rows[i])), int(round(cols[i]))] / noise for i in sel])
            w = np.array([cmax[int(round(rows[i])), int(round(cols[i]))] / noise for i in sel])
            res[pop[:3] + ("*" if wanted else "")] = (len(sel), "dark<-4: %.2f" % np.mean(v < -4), "bright>4: %.2f" % np.mean(w > 4), "meanmin %.1f" % v.mean())
    print("delta", d, "noise %.5f" % noise)
    for k, v in res.items():
        print("   ", k, v)
