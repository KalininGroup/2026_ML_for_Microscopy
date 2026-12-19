"""Offline harness for seed 204 saved tiles: truth in tile pixels, in-tile F1 with the grader's rule, categories of detections."""
import sys, json, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>")
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
RUN = "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/"


def load(path):
    spec = importlib.util.spec_from_file_location("skx", path)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    return S


S = load(RUN + "try2/skill.py")
P = np.load(LAB + "l3_truth204.npy")
J = json.load(open(LAB + "l3e2_seed204.json"))["res"]
Gn1, _, _, _ = S._frame_matrix(np.array(J["G_matrix_tile_mag"]))
pose0 = np.array(J["tile_poses_nm"][0])
px = 2.70465353
c0 = 1023.5
q = (P[:, :2] - pose0) @ Gn1.T
tcol, trow = q[:, 0] / px + c0 - 7.0, q[:, 1] / px + c0 + 8.0
LO, HI = 10.0, 30.0
want = (P[:, 2] >= LO) & (P[:, 2] <= HI) & (P[:, 3] <= 1.6)
inner = (tcol > 150) & (tcol < 1898) & (trow > 150) & (trow < 1898)
W = np.where(want & inner)[0]
Z = np.load(LAB + "l3c1_seed204.npz")


def score(dets, verbose=False):
    """dets: list of (col, row, d_est). Greedy match as the grader, restricted to the tile interior."""
    keep = [(c, r, d) for c, r, d in dets if 150 < c < 1898 and 150 < r < 1898]
    used = set()
    tp = 0
    cats = {"tp": 0, "other_round": 0, "rod": 0, "none": 0}
    for (cx, cy, de) in keep:
        hit = False
        for i in W:
            if i in used:
                continue
            if math.hypot((tcol[i] - cx) * px, (trow[i] - cy) * px) <= 0.5 * P[i, 2] + 5:
                used.add(i)
                tp += 1
                hit = True
                break
        if hit:
            cats["tp"] += 1
            continue
        # nearest non-wanted truth within 1.0 * d/2 + 8
        best = None
        for i in np.where(inner)[0]:
            dd = math.hypot((tcol[i] - cx) * px, (trow[i] - cy) * px)
            if dd <= 0.5 * P[i, 2] + 8 and (best is None or dd < best[0]):
                best = (dd, i)
        if best is None:
            cats["none"] += 1
        elif P[best[1], 3] > 1.6:
            cats["rod"] += 1
        else:
            cats["other_round"] += 1
    n = len(keep)
    prec = tp / n if n else 0.0
    rec = tp / len(W)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(n=n, tp=tp, prec=round(prec, 3), rec=round(rec, 3), f1=round(f1, 3), cats=cats)
