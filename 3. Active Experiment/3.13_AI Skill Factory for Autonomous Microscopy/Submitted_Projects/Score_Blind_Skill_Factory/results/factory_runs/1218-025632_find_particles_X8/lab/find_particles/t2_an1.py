import math, sys, json
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure, morphology
from factory.twin import bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
fn, px, cx, cy, dmin, dmax, amin, amax = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), 10, 30, 1.0, 1.6
a = np.load(LAB + fn).astype(float)
n = a.shape[0]
sig = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5
g = ndi.gaussian_filter(a, sig)
bg = ndi.gaussian_filter(a, 40)
r = g / bg - 1
mad = 1.4826 * np.median(np.abs(r - np.median(r)))
print("mad", mad)
for thr in (3.0, 4.0):
    M = r < -thr * mad
    M = morphology.remove_small_objects(M, 6)
    lab = measure.label(M)
    print("thr", thr, "blobs", lab.max())
M = morphology.remove_small_objects(r < -3.5 * mad, 6)
lab = measure.label(M)
props = measure.regionprops(lab)
cen = np.array([p.centroid for p in props])  # row, col
area = np.array([p.area for p in props])
print("blobs", len(cen))
ps = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
print("true particles", len(ps))
tp = np.array([[p["x_nm"] - cx, p["y_nm"] - cy] for p in ps])
dd = np.array([p["equivalent_diameter_nm"] for p in ps])
big = dd > 25
# detected blob positions in nm relative centre (image axes: col->x, row->y), then fit rotation+mirror
bn = np.stack([(cen[:, 1] - (n - 1) / 2) * px, (cen[:, 0] - (n - 1) / 2) * px], 1)
tree = cKDTree(tp)
best = None
for mir in (1, -1):
    for th in np.arange(-180, 180, 0.25):
        t = math.radians(th)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        Mx = R @ np.diag([1, mir])
        q = bn @ Mx.T
        dist, idx = tree.query(q)
        sc = (dist < 12).sum()
        if best is None or sc > best[0]:
            best = (sc, mir, th, Mx)
print("best score", best[:3], "of", len(bn))
Mx = best[3]
# refine: translation
q = bn @ Mx.T
dist, idx = tree.query(q)
ok = dist < 12
print("median residual vec", np.median(q[ok] - tp[idx[ok]], axis=0))
shift = np.median(q[ok] - tp[idx[ok]], axis=0)
q = q - shift
# per wanted particle: detection
want = np.array([(dmin <= p["equivalent_diameter_nm"] <= dmax) and (amin <= (p["size_nm"]["L"] / max(p["size_nm"].get("d", 1), 1e-6) if "L" in p["size_nm"] else 1.0) <= amax) for p in ps])
print("wanted", want.sum())
t2 = cKDTree(q)
for lo, hi in ((10, 15), (15, 20), (20, 30)):
    sel = np.where(want & (dd >= lo) & (dd < hi))[0]
    inside = [i for i in sel if abs(tp[i, 0]) < 3000 and abs(tp[i, 1]) < 3000]
    hit = 0
    for i in inside:
        d, j = t2.query(tp[i])
        if d <= 0.5 * dd[i] + 5:
            hit += 1
    print("d %d-%d: wanted in region %d, blob within tol %d" % (lo, hi, len(inside), hit))
# false positives: blobs not near any true particle
d_all, _ = tree.query(q)
print("blobs far from any true particle (>15nm):", int((d_all > 15).sum()), "of", len(q))
