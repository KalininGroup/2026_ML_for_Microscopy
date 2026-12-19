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
area = ndi.sum(mask, lab, range(1, nl + 1))
print("specks", nl, "sigma", sig, "median area", np.median(area))
variants = list(itertools.product((1, -1), (1, -1), (0, 1)))
for vr in variants:
    s1, s2, sw = vr
    pp = []
    for p in parts:
        dx, dy = p["x"] - meta["cx"], p["y"] - meta["cy"]
        u, v = (dy, dx) if sw else (dx, dy)
        col = 0.5 * (n - 1) + s1 * u / px; row = 0.5 * (n - 1) + s2 * v / px
        pp.append((row, col, p))
    P = np.array([[r, c_] for r, c_, _ in pp])
    # nearest particle distance for each speck
    dist = np.sqrt(((cen[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    nn = dist.min(1)
    print(vr, "specks with a particle within 4 px:", int((nn < 4).sum()), "median nn", round(float(np.median(nn)), 1))
