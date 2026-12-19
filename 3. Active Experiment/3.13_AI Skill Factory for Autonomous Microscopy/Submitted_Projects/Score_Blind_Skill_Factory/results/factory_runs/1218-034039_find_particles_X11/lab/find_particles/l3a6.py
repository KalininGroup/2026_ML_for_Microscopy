"""Offline detection variants on the saved seed 204 tile (11 kx, 2048 px, 8 s, underfocus 4.5 um): F1 inside the tile."""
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
im = np.load(LAB + "l3e1_seed204.npz")["t11_more1500"]
px = 2.70465353
c0 = 1023.5
lo, hi = 10.0, 30.0

# truth in tile pixel coordinates (col, row); (-7, +8) px = the stage return offset after the calibration moves (found by a shift scan)
q = (P[:, :2] - pose0) @ Gn1.T
tcol, trow = q[:, 0] / px + c0 - 7.0, q[:, 1] / px + c0 + 8.0
inner = (tcol > 150) & (tcol < 1898) & (trow > 150) & (trow < 1898)
want = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] >= 1.0) & (P[:, 3] <= 1.6)
Wi = np.where(want & inner)[0]
print("wanted in tile interior:", len(Wi))

lit = S._lit_mask(im)
r = np.where(lit, S._prep(im), 0.0)
dist = ndi.distance_transform_edt(np.pad(lit, 1))[1:-1, 1:-1]


def detect(sm, k, cr, min_area):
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
        if pr.area < min_area:
            continue
        cy, cx = pr.centroid
        cc = pr.coords
        if dist[cc[:, 0], cc[:, 1]].min() < 3.0:
            continue
        out.append(dict(row=cy, col=cx, area=float(pr.area), major=max(float(pr.axis_major_length), 1e-3),
                        minor=max(float(pr.axis_minor_length), 1e-3), solidity=float(pr.solidity)))
    return out


def evaluate(dets, lf, uf, iso_nm, asp_hi=1.84, sol=0.7):
    keep = []
    for dd in dets:
        d_eq, asp, kind = S._measure(dd, px)
        if not (lo * lf <= d_eq <= hi * uf):
            continue
        if dd["area"] >= 30 and dd["solidity"] < sol:
            continue
        if not (0.75 <= asp <= asp_hi):
            continue
        keep.append((dd["col"], dd["row"], d_eq))
    allc = np.array([[dd["col"], dd["row"]] for dd in dets]) if dets else np.zeros((0, 2))
    out = []
    for (cx, cy, de) in keep:
        if iso_nm > 0:
            dd_ = np.hypot(allc[:, 0] - cx, allc[:, 1] - cy) * px
            if (dd_ < iso_nm).sum() > 1:       # itself + at least one other component
                continue
        out.append((cx, cy, de))
    # dedup
    sel = []
    for c in out:
        if all(math.hypot(c[0] - s[0], c[1] - s[1]) * px >= 0.5 * min(c[2], s[2]) + 5 for s in sel):
            sel.append(c)
    # match
    used = set(); tp = 0; ninner = 0
    for (cx, cy, de) in sel:
        if not (150 < cx < 1898 and 150 < cy < 1898):
            continue
        ninner += 1
        for i in Wi:
            if i in used:
                continue
            if math.hypot((tcol[i] - cx) * px, (trow[i] - cy) * px) <= 0.5 * P[i, 2] + 5:
                used.add(i); tp += 1
                break
    prec = tp / ninner if ninner else 0.0
    rec = tp / len(Wi)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return ninner, tp, prec, rec, f1


for (sm, k, cr) in [(1.0, 3.0, 2), (1.0, 3.0, 3), (1.0, 3.0, 4), (1.5, 3.0, 2), (1.5, 3.0, 4), (1.0, 4.0, 3)]:
    dets = detect(sm, k, cr, 10.0)
    print("sm %.1f k %.1f closing %d: %d comps" % (sm, k, cr, len(dets)))
    for lf, uf, iso in [(0.85, 1.15, 0), (1.0, 1.15, 0), (1.0, 1.0, 0), (1.0, 1.0, 45), (1.0, 1.15, 60), (0.85, 1.15, 60)]:
        n, tp, pr_, rc, f1 = evaluate(dets, lf, uf, iso)
        print("   lf %.2f uf %.2f iso %2d: returned %3d tp %3d prec %.2f rec %.2f F1 %.3f" % (lf, uf, iso, n, tp, pr_, rc, f1))
