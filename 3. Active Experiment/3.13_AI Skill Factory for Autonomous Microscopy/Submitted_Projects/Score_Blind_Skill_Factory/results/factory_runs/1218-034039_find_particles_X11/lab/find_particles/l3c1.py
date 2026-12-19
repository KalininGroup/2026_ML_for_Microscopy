"""L3 try2 exp 1: seed 204 (10-30 nm cubes).  Replays the skill head (flood, scan, 11 kx flood-up) and takes 8 s 2048 px tiles
at the SAME place for a series of defocus values; scores them with the truth (transform of l3b1.py)."""
import sys, json, time, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
P = np.load(LAB + "l3_truth204.npy")
J = json.load(open(LAB + "l3e2_seed204.json"))["res"]
Gn1, _, _, _ = S._frame_matrix(np.array(J["G_matrix_tile_mag"]))
pose0 = np.array(J["tile_poses_nm"][0])
px = 2.70465353
c0 = 1023.5
q = (P[:, :2] - pose0) @ Gn1.T
tcol, trow = q[:, 0] / px + c0 - 7.0, q[:, 1] / px + c0 + 8.0
inner = (tcol > 150) & (tcol < 1898) & (trow > 150) & (trow < 1898)
want = (P[:, 2] >= 10) & (P[:, 2] <= 30) & (P[:, 3] >= 1.0) & (P[:, 3] <= 1.6)
W = np.where(want & inner)[0]


def zstats(im):
    lit = S._lit_mask(im)
    r = np.where(lit, S._prep(im), 0.0)
    g = ndi.gaussian_filter(r, 1.0)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    zs = np.array([-g[int(round(trow[i])) - 3:int(round(trow[i])) + 4, int(round(tcol[i])) - 3:int(round(tcol[i])) + 4].min() / sg for i in W])
    return sg, zs


def f1_tile(im, sm=1.5, k=3.0, cr=2, iso=60.0):
    lit = S._lit_mask(im)
    r = np.where(lit, S._prep(im), 0.0)
    dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
    g = ndi.gaussian_filter(r, sm)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    mask = (g < -k * sg) & lit
    mask = ndi.binary_closing(mask, structure=morphology.disk(cr))
    mask = ndi.binary_fill_holes(mask)
    lab = measure.label(mask)
    dets = []
    for pr in measure.regionprops(lab):
        if pr.area < 10:
            continue
        cy, cx = pr.centroid
        cc = pr.coords
        if dist[cc[:, 0], cc[:, 1]].min() < 3.0:
            continue
        dets.append(dict(row=cy, col=cx, area=float(pr.area), major=max(float(pr.axis_major_length), 1e-3),
                         minor=max(float(pr.axis_minor_length), 1e-3), solidity=float(pr.solidity)))
    allc = np.array([[d["col"], d["row"]] for d in dets]) if dets else np.zeros((0, 2))
    keep = []
    for dd in dets:
        d_eq, asp, kind = S._measure(dd, px)
        if not (10 * 0.85 <= d_eq <= 30 * 1.15):
            continue
        if dd["area"] >= 30 and dd["solidity"] < 0.7:
            continue
        if not (0.75 <= asp <= 1.84):
            continue
        if iso > 0:
            dd_ = np.hypot(allc[:, 0] - dd["col"], allc[:, 1] - dd["row"]) * px
            if (dd_ < iso).sum() > 1:
                continue
        keep.append((dd["col"], dd["row"], d_eq))
    used = set(); tp = 0; n = 0
    for (cx, cy, de) in keep:
        if not (150 < cx < 1898 and 150 < cy < 1898):
            continue
        n += 1
        for i in W:
            if i in used:
                continue
            if math.hypot((tcol[i] - cx) * px, (trow[i] - cy) * px) <= 0.5 * P[i, 2] + 5:
                used.add(i); tp += 1
                break
    prec = tp / n if n else 0.0
    rec = tp / len(W)
    return n, tp, prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0), len(dets)


sk = bench()
seed = 204
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    d0 = float(f.defocus)
    I0 = float(o.intensity)
    mag0 = o.magnification.value
    log = []
    I1, u = S._flood(m, I0, log)
    res = {}
    dz = S._defocus_search(m, f, d0, 10.0, log, res)
    print("scan", res["defocus_scan_contrast"], "f0", res["defocus_lowest_contrast_nm"], "dz skill", dz)
    a20, px20 = S._grab(m, 1024, 1.5)
    mags = list(o.magnification.available_values)
    newmag = S._pick_mag(mags, mag0, px20 * 1024, 0.9 * 6000.0)
    o.magnification.value = newmag
    I2, u2, med2 = S._flood_up(m, I1, log)
    print("tile mag", newmag.nominal, "I", I2, u2, med2)
    out = {}
    f0 = float(res["defocus_lowest_contrast_nm"])
    for U in (4000.0, 5000.0, 6500.0, 8000.0, 10000.0, 13000.0):
        d = f0 - U
        S._set_defocus(f, d0, d)
        t = time.time()
        im, pxx = S._grab(m, 2048, 8.0)
        out["U%d" % U] = im
        sg, zs = zstats(im)
        n, tp, pr_, rc, f1, nd = f1_tile(im)
        print("U %5d (dz %7.0f): px %.4f sg %.5f z_med %.1f frac>4 %.2f | tile F1: returned %d tp %d prec %.2f rec %.2f F1 %.3f (%d comps) t %.0f s"
              % (U, d, pxx, sg, np.median(zs), (zs > 4).mean(), n, tp, pr_, rc, f1, nd, time.time() - t), flush=True)
    f.defocus = d0
    o.magnification.value = mag0
    o.intensity = I0
np.savez(LAB + "l3c1_seed204.npz", **out)
