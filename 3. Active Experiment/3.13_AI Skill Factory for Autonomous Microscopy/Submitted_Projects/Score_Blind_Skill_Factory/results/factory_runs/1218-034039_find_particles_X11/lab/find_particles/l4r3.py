"""Seed 1 (10-30 nm rods): cluster-of-dots detector, offline.  Truth only for scoring."""
import os, sys, math, time
os.environ["TAG"] = "e3"
os.environ["SEED"] = "1"
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
import l4f
from l4f import *
from skimage import measure, morphology

lam = res["electron_wavelength_pm"] * 1e-3
asp_t = tr[:, 3]

# recall ceiling: any component centroid (3 sigma, closing 2) within the grader tolerance of a wanted rod
allc = []
for ti in range(len(tiles)):
    dets, info = l4f.comps(ti, 2, 3.0, 1.0)
    for dd in dets:
        if dd["cut"]:
            continue
        q = np.array([(dd["col"] - 1023.5) * px, (dd["row"] - 1023.5) * px])
        X = poses[ti] + Ginv @ q
        allc.append((X[0], X[1], dd["area"]))
allc = np.array(allc)
hit = 0
for i in WANT:
    d = np.hypot(allc[:, 0] - tr[i, 0], allc[:, 1] - tr[i, 1])
    if (d <= 0.5 * tr[i, 2] + 5).any():
        hit += 1
print("wanted", len(WANT), "with any component within tolerance of the centre:", hit)

# cluster detector
def clusters(ti, R, k=3.0):
    a = tiles[ti]
    lit = S._lit_mask(a)
    r = np.where(lit, S._prep(a), 0.0)
    dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    g = ndi.gaussian_filter(r, 1.0)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    mask = (g < -k * sg) & lit
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, structure=morphology.disk(2)))
    lab = measure.label(mask)
    areas = np.bincount(lab.ravel())
    keep = areas >= 10
    keep[0] = False
    mask = keep[lab]
    big = ndi.binary_dilation(mask, structure=morphology.disk(int(R)))
    cl = measure.label(big)
    lab2 = np.where(mask, cl, 0)
    out = []
    for pr in measure.regionprops(lab2):
        cc = pr.coords
        if dist[cc[:, 0], cc[:, 1]].min() < 3:
            continue
        # length / width from second moments of the (unfilled) dark pixels
        M = max(pr.axis_major_length, 1e-3)
        mn = max(pr.axis_minor_length, 1e-3)
        out.append(dict(row=pr.centroid[0], col=pr.centroid[1], area=float(pr.area), major=M, minor=mn, n_pix=len(cc),
                        n_dots=int(len(np.unique(lab[cc[:, 0], cc[:, 1]]))), solidity=float(pr.solidity),
                        z=float(-g[cc[:, 0], cc[:, 1]].mean() / sg)))
    return out


def run_sel(R, pred):
    found = []
    for ti in range(len(tiles)):
        for dd in clusters(ti, R):
            if not pred(dd):
                continue
            q = np.array([(dd["col"] - 1023.5) * px, (dd["row"] - 1023.5) * px])
            X = poses[ti] + Ginv @ q
            if abs(X[0] - x0) > 3060 or abs(X[1] - y0) > 3060:
                continue
            cheb = [float(np.max(np.abs(Gn1 @ (X - p)))) for p in poses]
            if int(np.argmin(cheb)) != ti:
                continue
            found.append(dict(x=float(X[0]), y=float(X[1]), cen=math.hypot(dd["col"] - 1023.5, dd["row"] - 1023.5)))
    found.sort(key=lambda f: f["cen"])
    sel = []
    for f in found:
        if not any(math.hypot(f["x"] - k_["x"], f["y"] - k_["y"]) < 15.0 for k_ in sel):
            sel.append(f)
    return [(f["x"], f["y"]) for f in sel]


t0 = time.time()
rows = []
for R in (3, 5, 8, 11):
    # cluster extent in nm: major axis of the second-moment ellipse * 0.866*... report raw major*px
    for (mlo, mhi) in ((20, 80), (25, 70), (30, 90), (0, 999)):
        for ndot_max in (1, 2, 4, 99):
            def pred(dd, mlo=mlo, mhi=mhi, ndot_max=ndot_max):
                Lm = dd["major"] * px
                return mlo <= Lm <= mhi and dd["n_dots"] <= ndot_max
            g = grade(run_sel(R, pred))
            rows.append((g["f1"], R, mlo, mhi, ndot_max, g))
rows.sort(key=lambda r: -r[0])
for r in rows[:10]:
    print(r[:5], {k: v for k, v in r[5].items() if k != "cats"}, r[5]["cats"])
print("time", time.time() - t0)
