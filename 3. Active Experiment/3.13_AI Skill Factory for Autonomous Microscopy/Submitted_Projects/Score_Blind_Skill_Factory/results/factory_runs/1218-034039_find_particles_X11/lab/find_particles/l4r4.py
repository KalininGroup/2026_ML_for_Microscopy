"""Seed 1 (10-30 nm rods): cluster-of-dots detector, offline (fast: clusters cached per R).  argv: R values."""
import os, sys, math, time
os.environ["TAG"] = "e3"
os.environ["SEED"] = "1"
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
import l4f
from l4f import *
from skimage import measure, morphology

Rs = [int(v) for v in sys.argv[1:]] or [5]
t0 = time.time()
base = []
for ti in range(len(tiles)):
    a = tiles[ti]
    lit = S._lit_mask(a)
    r = np.where(lit, S._prep(a), 0.0)
    dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    g = ndi.gaussian_filter(r, 1.0)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    mask = (g < -3.0 * sg) & lit
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, structure=morphology.disk(2)))
    lab = measure.label(mask)
    areas = np.bincount(lab.ravel())
    keep = areas >= 10
    keep[0] = False
    mask = keep[lab]
    lab = np.where(mask, lab, 0)
    base.append((mask, lab, dist, g, sg))
print("base done", time.time() - t0, flush=True)

CL = {}
for R in Rs:
    for ti in range(len(tiles)):
        mask, lab, dist, g, sg = base[ti]
        big = ndi.binary_dilation(mask, structure=morphology.disk(int(R)))
        cl = measure.label(big)
        lab2 = np.where(mask, cl, 0)
        out = []
        for pr in measure.regionprops(lab2):
            cc = pr.coords
            if dist[cc[:, 0], cc[:, 1]].min() < 3:
                continue
            q = np.array([(pr.centroid[1] - 1023.5) * px, (pr.centroid[0] - 1023.5) * px])
            X = poses[ti] + Ginv @ q
            if abs(X[0] - x0) > 3060 or abs(X[1] - y0) > 3060:
                continue
            cheb = [float(np.max(np.abs(Gn1 @ (X - p)))) for p in poses]
            if int(np.argmin(cheb)) != ti:
                continue
            out.append(dict(x=float(X[0]), y=float(X[1]), cen=math.hypot(pr.centroid[1] - 1023.5, pr.centroid[0] - 1023.5),
                            major=max(pr.axis_major_length, 1e-3) * px, minor=max(pr.axis_minor_length, 1e-3) * px,
                            n_dots=int(len(np.unique(lab[cc[:, 0], cc[:, 1]]))), area=float(pr.area) * px * px,
                            z=float(-g[cc[:, 0], cc[:, 1]].mean() / sg)))
        CL[(R, ti)] = out
    print("R", R, "clusters", sum(len(CL[(R, ti)]) for ti in range(len(tiles))), time.time() - t0, flush=True)


def sel(R, pred):
    found = [d for ti in range(len(tiles)) for d in CL[(R, ti)] if pred(d)]
    found.sort(key=lambda f: f["cen"])
    out = []
    for f in found:
        if not any(math.hypot(f["x"] - k_["x"], f["y"] - k_["y"]) < 15.0 for k_ in out):
            out.append(f)
    return [(f["x"], f["y"]) for f in out]


rows = []
for R in Rs:
    for (mlo, mhi) in ((20, 80), (25, 70), (30, 90), (0, 999)):
        for ndot_max in (1, 2, 4, 99):
            for zmin in (0.0, 8.0):
                g = grade(sel(R, lambda d: mlo <= d["major"] <= mhi and d["n_dots"] <= ndot_max and d["z"] >= zmin))
                rows.append((g["f1"], R, mlo, mhi, ndot_max, zmin, g))
rows.sort(key=lambda r: -r[0])
for r in rows[:8]:
    print(r[:6], {k: v for k, v in r[6].items() if k != "cats"}, r[6]["cats"])
print("time", time.time() - t0)
