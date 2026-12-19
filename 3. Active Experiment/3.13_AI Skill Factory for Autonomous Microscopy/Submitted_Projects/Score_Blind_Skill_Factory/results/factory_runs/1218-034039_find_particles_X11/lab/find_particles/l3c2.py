"""Offline detection grid on the saved seed 204 tiles at high underfocus (l3c1): in-tile F1 vs threshold / smoothing / windows."""
import json, sys, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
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
name = sys.argv[1]
im = np.load(LAB + "l3c1_seed204.npz")[name]
lit = S._lit_mask(im)
r = np.where(lit, S._prep(im), 0.0)
dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]
print(name, "wanted", len(W), flush=True)


def detect(sm, k, cr):
    g = ndi.gaussian_filter(r, sm)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    mask = (g < -k * sg) & lit
    if cr > 0:
        mask = ndi.binary_closing(mask, structure=morphology.disk(cr))
    mask = ndi.binary_fill_holes(mask)
    lab = measure.label(mask)
    out = []
    for pr in measure.regionprops(lab):
        if pr.area < 8:
            continue
        cy, cx = pr.centroid
        cc = pr.coords
        if dist[cc[:, 0], cc[:, 1]].min() < 3.0:
            continue
        out.append(dict(row=cy, col=cx, area=float(pr.area), major=max(float(pr.axis_major_length), 1e-3),
                        minor=max(float(pr.axis_minor_length), 1e-3), solidity=float(pr.solidity),
                        z=float(-g[cc[:, 0], cc[:, 1]].mean() / sg)))
    return out


def evaluate(dets, lf, uf, iso, ahi, corr):
    allc = np.array([[d["col"], d["row"]] for d in dets])
    keep = []
    for dd in dets:
        A, M, mn = dd["area"], dd["major"], dd["minor"]
        ar = M / mn
        if ar >= 2.2:
            d_eq, asp, kind = S._measure(dd, px)
        else:
            d_eq, asp = corr * 2 * math.sqrt(A / math.pi) * px, ar
        if not (10 * lf <= d_eq <= 30 * uf):
            continue
        if dd["area"] >= 30 and dd["solidity"] < 0.7:
            continue
        if not (0.75 <= asp <= ahi):
            continue
        if iso > 0:
            dd_ = np.hypot(allc[:, 0] - dd["col"], allc[:, 1] - dd["row"]) * px
            if (dd_ < iso).sum() > 1:
                continue
        keep.append((dd["col"], dd["row"], d_eq))
    used = set(); tp = 0; n = 0
    sel = []
    for c in keep:
        if all(math.hypot(c[0] - s[0], c[1] - s[1]) * px >= 0.5 * min(c[2], s[2]) + 5 for s in sel):
            sel.append(c)
    for (cx, cy, de) in sel:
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
    return n, tp, prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


rows = []
for sm in (1.0, 2.0):
    for k in (3.0, 6.0, 10.0):
        for cr in (1, 3):
            dets = detect(sm, k, cr)
            for (lf, uf) in ((0.85, 1.15), (0.7, 1.3), (1.0, 1.0)):
                for iso in (0, 60):
                    for ahi in (1.84, 1.5):
                        for corr in (1.04, 0.9):
                            n, tp, pr_, rc, f1 = evaluate(dets, lf, uf, iso, ahi, corr)
                            rows.append((f1, n, tp, pr_, rc, sm, k, cr, lf, uf, iso, ahi, corr, len(dets)))
rows.sort(key=lambda t: -t[0])
for t in rows[:14]:
    print("F1 %.3f ret %d tp %d prec %.2f rec %.2f | sm %.1f k %.0f cr %d win %.2f/%.2f iso %d ahi %.2f corr %.2f (%d comps)" % t)
base = [t for t in rows if t[5] == 1.0 and t[6] == 3.0 and t[7] == 3 and t[8] == 0.85 and t[10] == 0 and t[11] == 1.84 and t[12] == 1.04]
print("baseline-like:", base[:1])
