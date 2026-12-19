"""Full-run offline evaluator: 5 saved tiles of seed 204 (try2 skill run), grader-style scoring in the +-3 um box."""
import sys, json, math, pickle, os
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import load, RUN, LAB

S = load(RUN + "try2/skill.py")
TAG = os.environ.get("TAG", "e1")
SEED = int(os.environ.get("SEED", "204"))
D = np.load(LAB + "l4%s_seed%d.npz" % (TAG, SEED))
J = json.load(open(LAB + "l4%s_seed%d.json" % (TAG, SEED)))
res = J["res"]
params = J["params"]
LO, HI = params["size_nm"]
A_LO, A_HI = params["aspect"]
tr = D["truth"]
x0, y0 = D["start"]
px = 2.70465353
Gn1, *_ = S._frame_matrix(np.array(res["G_matrix_tile_mag"]))
Ginv = np.linalg.inv(Gn1)
poses = np.array(res["tile_poses_nm"])
names = [k for k in D.files if k.startswith("img") and D[k].shape[0] == 2048]
tiles = [D[k].astype(float) for k in names]
box = (np.abs(tr[:, 0] - x0) <= 3000) & (np.abs(tr[:, 1] - y0) <= 3000)
want = box & (tr[:, 2] >= LO) & (tr[:, 2] <= HI) & (tr[:, 3] >= A_LO) & (tr[:, 3] <= A_HI)
WANT = np.where(want)[0]
print("seed", SEED, "wanted in box", len(WANT), "size", LO, HI, "aspect", A_LO, A_HI, "tiles", len(tiles))


def grade(found):
    used, tp = set(), 0
    cats = dict(tp=0, other_round=0, rod=0, none=0)
    allbox = np.where(box)[0]
    for x, y in found:
        hit = False
        for i in WANT:
            if i in used:
                continue
            if math.hypot(tr[i, 0] - x, tr[i, 1] - y) <= 0.5 * tr[i, 2] + 5:
                used.add(i); tp += 1; hit = True
                break
        if hit:
            cats["tp"] += 1
            continue
        d = np.hypot(tr[allbox, 0] - x, tr[allbox, 1] - y)
        j = int(np.argmin(d))
        i = allbox[j]
        if d[j] > 0.5 * tr[i, 2] + 8:
            cats["none"] += 1
        elif tr[i, 3] >= 3:
            cats["rod"] += 1
        else:
            cats["other_round"] += 1
    n = len(found)
    prec = tp / n if n else 0.0
    rec = tp / len(WANT)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(n=n, tp=tp, prec=round(prec, 3), rec=round(rec, 3), f1=round(f1, 3), cats=cats)


_cache = {}


def comps(ti, closing=3, k=3.0, sm=1.0):
    key = (ti, closing, k, sm)
    if key in _cache:
        return _cache[key]
    a = tiles[ti]
    dets, info = S._detect(a, px, LO, k_thr=k, sm=sm, closing=closing)
    pts = info["pts"]
    areas = np.array([d["area"] for d in dets])
    for n_, dd in enumerate(dets):
        dpt = np.hypot(pts[:, 0] - dd["row"], pts[:, 1] - dd["col"]) * px
        dd["nn30"] = int((dpt < 30).sum()) - 1
        dd["nn45"] = int((dpt < 45).sum()) - 1
        dd["nn60"] = int((dpt < 60).sum()) - 1
        dd["nn90"] = int((dpt < 90).sum()) - 1
        o = np.sort(dpt)
        dd["nnd"] = float(o[1]) if len(o) > 1 else 1e9
        msk = (dpt < 60) & (dpt > 0)
        dd["maxarea60"] = float(areas[msk].max()) if msk.any() else 0.0
        dd["sumarea45"] = float(areas[(dpt < 45) & (dpt > 0)].sum())
    _cache[key] = (dets, info)
    return dets, info


def select(pred, closing=3, k=3.0, sm=1.0, tol_dup=None):
    """pred(dd, d_eq, asp, kind) -> bool.  Returns found positions after tile-border and duplicate handling as in the skill."""
    found = []
    for ti in range(len(tiles)):
        dets, info = comps(ti, closing, k, sm)
        for dd in dets:
            if dd["cut"]:
                continue
            d_eq, asp, kind = S._measure(dd, px)
            if not pred(dd, d_eq, asp, kind):
                continue
            q = np.array([(dd["col"] - 1023.5) * px, (dd["row"] - 1023.5) * px])
            X = poses[ti] + Ginv @ q
            if abs(X[0] - x0) > 3060 or abs(X[1] - y0) > 3060:
                continue
            cheb = [float(np.max(np.abs(Gn1 @ (X - p)))) for p in poses]
            if int(np.argmin(cheb)) != ti:
                continue
            cen = math.hypot(dd["col"] - 1023.5, dd["row"] - 1023.5)
            found.append(dict(x=float(X[0]), y=float(X[1]), d=d_eq, cen=cen))
    found.sort(key=lambda f: f["cen"])
    sel = []
    for f in found:
        if not any(math.hypot(f["x"] - k_["x"], f["y"] - k_["y"]) < 0.5 * min(f["d"], k_["d"]) + 5.0 for k_ in sel):
            sel.append(f)
    return [(f["x"], f["y"]) for f in sel]


if __name__ == "__main__":
    def base(dd, d_eq, asp, kind):
        if not (LO * 0.7 <= d_eq <= HI * 1.3):
            return False
        if dd["area"] >= 30 and dd["solidity"] < 0.7:
            return False
        if not (A_LO * 0.75 <= asp <= A_HI * 1.15):
            return False
        if kind == "round" and dd["nn60"] > 0:
            return False
        return True
    print("baseline (try2 rule)", grade(select(base)))
