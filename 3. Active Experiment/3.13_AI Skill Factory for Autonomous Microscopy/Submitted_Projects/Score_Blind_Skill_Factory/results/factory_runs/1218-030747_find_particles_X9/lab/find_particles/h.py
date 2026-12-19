"""Offline harness: detection function over saved tiles -> F1 with truth (analysis only)."""
import importlib.util
import math
import pickle
import numpy as np

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SK = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("prev_skill", SK)
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)


def load(seed):
    R = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    Z = np.load(LAB + "exp1_tiles_seed%d.npz" % seed)
    return R, Z["imgs"].astype(float), float(Z["px"])


def evaluate(seed, detect, verbose=True, tiles=None):
    R, imgs, px = load(seed)
    log = R["out"]["log"]
    A = np.array(log["axis_matrix_A"])
    x0, y0 = R["centre"]
    lo, hi = R["params"]["size_nm"]; asp = R["params"]["aspect"]
    cen = np.array(log["tile_centres_rel_nm"]) + np.array([x0, y0])
    dets = []
    n = imgs.shape[1]
    for ti in (tiles if tiles is not None else range(len(imgs))):
        found = detect(imgs[ti], px, lo, hi, asp, {})
        for (cx, cy, deq, ae, edge) in found:
            dv = np.array([(cx - (n - 1) / 2.0) * px, (cy - (n - 1) / 2.0) * px])
            P = cen[ti] + A.T @ dv
            dets.append((P[0], P[1], deq, ae, edge))
    dets.sort(key=lambda t: -t[4])
    keep = []
    for (x, y, deq, ae, edge) in dets:
        if abs(x - x0) > 3000 or abs(y - y0) > 3000:
            continue
        if any(math.hypot(x - xk, y - yk) < 0.5 * max(deq, dk) + 4.0 for (xk, yk, dk, _, _) in keep):
            continue
        keep.append((x, y, deq, ae, edge))
    ps = [p for p in R["parts"] if abs(p["sx"] - x0) <= 3000 and abs(p["sy"] - y0) <= 3000
          and lo <= p["equivalent_diameter_nm"] <= hi and asp[0] <= p["asp"] <= asp[1]]
    used, tp = set(), 0
    for (x, y, *_r) in keep:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["sx"] - x, p["sy"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(keep) if keep else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    if verbose:
        print("seed %d: true %d found %d matched %d  P %.3f R %.3f F1 %.3f" % (seed, len(ps), len(keep), tp, prec, rec, f1))
    return f1, keep, ps, used
