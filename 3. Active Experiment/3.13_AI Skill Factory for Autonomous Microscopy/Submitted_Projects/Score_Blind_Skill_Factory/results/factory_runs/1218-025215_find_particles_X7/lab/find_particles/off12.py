import sys, json, itertools
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]); d = int(sys.argv[2])
meta = json.load(open(LAB + "exp6_s%d_meta.json" % seed))
parts = json.load(open(LAB + "exp6_s%d_parts.json" % seed))
px = meta["px"]; n = 1024
img = np.load(LAB + "exp6_s%d_d%d.npy" % (seed, d)).astype(float)
b = 8
small = img.reshape(n // b, b, n // b, b).mean(axis=(1, 3))
bg = ndi.zoom(ndi.gaussian_filter(ndi.median_filter(small, size=15, mode="nearest"), 2.0), b, order=1)
c = ndi.gaussian_filter(img / bg - 1, 1.0)
sig = 1.4826 * np.median(np.abs(c - np.median(c)))
mask = c < -6 * sig
lab, nl = ndi.label(mask)
cen = np.array(ndi.center_of_mass(mask, lab, range(1, nl + 1)))   # row, col
variants = list(itertools.product((1, -1), (1, -1), (0, 1)))
best = []
for vr in variants:
    s1, s2, sw = vr
    for ang in np.arange(-25, 25.1, 1.0):
        a = np.deg2rad(ang); ca, sa = np.cos(a), np.sin(a)
        pp = []
        for p in parts:
            dx, dy = p["x"] - meta["cx"], p["y"] - meta["cy"]
            dx, dy = ca * dx - sa * dy, sa * dx + ca * dy
            u, v = (dy, dx) if sw else (dx, dy)
            pp.append((0.5 * (n - 1) + s2 * v / px, 0.5 * (n - 1) + s1 * u / px))
        P = np.array(pp)
        # votes: displacement speck - particle within 60 px
        dr = cen[:, None, 0] - P[None, :, 0]; dc = cen[:, None, 1] - P[None, :, 1]
        ok = (np.abs(dr) < 60) & (np.abs(dc) < 60)
        H, _, _ = np.histogram2d(dr[ok], dc[ok], bins=40, range=[[-60, 60], [-60, 60]])
        best.append((H.max(), vr, ang, np.unravel_index(np.argmax(H), H.shape)))
best.sort(key=lambda t: -t[0])
for t in best[:8]:
    print(t)
print("median", np.median([t[0] for t in best]), "n specks", nl)
