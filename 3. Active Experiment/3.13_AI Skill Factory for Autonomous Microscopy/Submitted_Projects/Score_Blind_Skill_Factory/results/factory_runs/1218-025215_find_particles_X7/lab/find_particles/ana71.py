"""Rim mask from long connected structures of the large-scale gradient; check against the returned positions. usage: ana71.py seed"""
import sys, json, math
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology
LAB = "results/factory_runs/1218-025215_find_printles_X7/lab/find_particles/".replace("printles", "particles")
seed = int(sys.argv[1])
T = np.load(LAB + "exp70_s%d_tiles.npy" % seed)
J = json.load(open(LAB + "exp70_s%d.json" % seed))
keys = J["keys"]
dets = np.array(J["dets"])
px = J["info"]["px_nm"]
truth = np.array(J["truth"])
wanted = np.array(J["wanted"])
ix, iy, ic, ir, it = (keys.index(k) for k in ("x", "y", "col", "row", "tile"))


def rim_mask(img, px_nm, sig_nm=32.0, k=8.0, len_nm=800.0, grow_nm=40.0):
    s = ndi.gaussian_filter(img.astype(float), sig_nm / px_nm, mode="nearest")
    s = s / s.mean()
    gy, gx = np.gradient(s)
    g = np.hypot(gx, gy)
    g[:5, :] = 0; g[-5:, :] = 0; g[:, :5] = 0; g[:, -5:] = 0
    base = np.median(g)
    m = g > k * base
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    out = np.zeros_like(m)
    for l in range(1, n + 1):
        comp = lab == l
        if comp.sum() < 20:
            continue
        sk = morphology.skeletonize(comp)
        if sk.sum() * px_nm >= len_nm:
            out |= comp
    d = ndi.distance_transform_edt(~out) * px_nm
    return d, out.mean()


# returned positions -> det index
pos = np.array(J["positions"])
D = dets[:, [ix, iy]]
idx = []
for p in pos:
    j = int(np.argmin(np.hypot(D[:, 0] - p[0], D[:, 1] - p[1])))
    idx.append(j)
idx = np.array(idx)
# matched? nearest wanted truth within 0.5 d + 5
tx = truth[:, :2]
tol = 0.5 * truth[:, 2] + 5.0
def is_match(p):
    dd = np.hypot(tx[:, 0] - p[0], tx[:, 1] - p[1])
    return bool(np.any((dd <= tol) & wanted))

match = np.array([is_match(p) for p in pos])
print("returned", len(pos), "matched-by-position", int(match.sum()), "(grader-like, double counting possible)")
for k in (3.5,):
    for sig in (48.0,):
        dist_all = {}
        fr = []
        for t in range(T.shape[0]):
            d, f = rim_mask(T[t], px, sig_nm=sig, k=k)
            dist_all[t] = d
            fr.append(f)
        dd = np.array([dist_all[int(dets[j, it])][int(round(dets[j, ir])), int(round(dets[j, ic]))] for j in idx])
        out = []
        for lim in (20.0, 40.0, 80.0):
            fl = dd <= lim
            out.append("lim%3d flagged %3d (matched %2d)" % (lim, fl.sum(), (fl & match).sum()))
        print("k %5.1f sig %4.0f maskfrac %s | %s" % (k, sig, ",".join("%.3f" % f for f in fr), " | ".join(out)))
