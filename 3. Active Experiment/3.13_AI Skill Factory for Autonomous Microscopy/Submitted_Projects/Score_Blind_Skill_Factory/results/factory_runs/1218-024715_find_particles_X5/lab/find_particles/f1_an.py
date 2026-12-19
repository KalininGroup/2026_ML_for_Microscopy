import json, sys, math
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
d = np.load(LAB + "f1_%d.npy" % seed)
J = json.load(open(LAB + "f1_%d.json" % seed))
last = J["last"]
px = J["px"]
cx, cy = last["centre_nm"]
parts = last["objects"]["particles"]
print("n objects", len(parts), "keys", list(parts[0].keys()))
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts])
E = np.array([p["equivalent_diameter_nm"] for p in parts])
shape = [p["shape"] for p in parts]
print("shape counts", {s: shape.count(s) for s in set(shape)}, "eqd pct", np.percentile(E, [0, 25, 50, 75, 100]))
# flat-field
n = d.shape[0]
f = 8
small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
bg = ndi.zoom(ndi.median_filter(small, size=9, mode="nearest"), f, order=1)
rel = d / bg - 1.0
hp = rel - ndi.gaussian_filter(rel, 4.0)
rms = np.sqrt(ndi.gaussian_filter(hp ** 2, 2.0))
print("rel std", rel.std(), "rms median", np.median(rms))
rel_s = ndi.gaussian_filter(rel, 1.5)
# 8 mappings: image (col,row) from (dx,dy) specimen
maps = {}
for name, M in {
    "id (col=dx,row=dy)": np.array([[1, 0], [0, 1]]),
    "flipx": np.array([[-1, 0], [0, 1]]),
    "flipy": np.array([[1, 0], [0, -1]]),
    "rot180": np.array([[-1, 0], [0, -1]]),
    "swap (col=dy,row=dx)": np.array([[0, 1], [1, 0]]),
    "swap,-,-": np.array([[0, -1], [-1, 0]]),
    "col=dy,row=-dx": np.array([[0, 1], [-1, 0]]),
    "col=-dy,row=dx": np.array([[0, -1], [1, 0]]),
}.items():
    maps[name] = M
rng = np.random.default_rng(0)
cen = (n - 1) / 2.0
res = {}
for name, M in maps.items():
    dxy = (P - np.array([cx, cy])) / px
    cr = dxy @ M.T + cen
    ok = (cr[:, 0] > 10) & (cr[:, 0] < n - 10) & (cr[:, 1] > 10) & (cr[:, 1] < n - 10)
    c = cr[ok]
    vals = ndi.map_coordinates(rms, [c[:, 1], c[:, 0]], order=1)
    vs = ndi.map_coordinates(np.abs(rel_s), [c[:, 1], c[:, 0]], order=1)
    # random control
    rc = rng.uniform(10, n - 10, size=(2000, 2))
    rv = ndi.map_coordinates(rms, [rc[:, 1], rc[:, 0]], order=1)
    rvs = ndi.map_coordinates(np.abs(rel_s), [rc[:, 1], rc[:, 0]], order=1)
    res[name] = (ok.sum(), vals.mean(), rv.mean(), vs.mean(), rvs.mean())
    print("%-24s n=%d rms at particles %.4f vs random %.4f ratio %.2f | |rel_s| %.4f vs %.4f ratio %.2f" % (name, ok.sum(), vals.mean(), rv.mean(), vals.mean() / rv.mean(), vs.mean(), rvs.mean(), vs.mean() / rvs.mean()))
