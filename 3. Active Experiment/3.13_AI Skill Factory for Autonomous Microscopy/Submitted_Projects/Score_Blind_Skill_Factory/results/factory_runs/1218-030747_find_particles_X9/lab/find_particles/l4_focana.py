import importlib.util, pickle, sys, collections, math
import numpy as np
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SK = sys.argv[2] if len(sys.argv) > 2 else "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l4_focus_s%d.pkl" % seed, "rb"))
P = D["P"]; prm = D["params"]
lo, hi = prm["size_nm"]; asp = tuple(prm["aspect"])
T = np.array([[p["x"], p["y"], p["d"], p["asp"]] for p in P])
want = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= asp[0]) & (T[:, 3] <= asp[1])
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])


def classify(found, c, px, n=1024):
    """found: list of (cx, cy, deq, ae, edge) in image px coords.  Returns Counter and list of labels."""
    cen = np.array(c)
    rel = (A @ (T[:, :2] - cen).T).T / px + (n - 1) / 2.0           # image col,row of every particle
    inside = (rel[:, 0] > 20) & (rel[:, 0] < n - 20) & (rel[:, 1] > 20) & (rel[:, 1] < n - 20)
    used = set(); lab = []
    for f in found:
        dd = np.hypot(rel[:, 0] - f[0], rel[:, 1] - f[1]) * px
        tol = 0.5 * T[:, 2] + 5
        ok = [j for j in np.where((dd <= tol) & want & inside)[0] if j not in used]
        if ok:
            j = min(ok, key=lambda j: dd[j]); used.add(j); lab.append("match"); continue
        near = np.where(dd <= tol)[0]
        if len(near):
            j = min(near, key=lambda j: dd[j])
            lab.append("%s_d%s" % (P[j]["shape"], "<lo" if T[j, 2] < lo else (">hi" if T[j, 2] > hi else "in")))
        else:
            lab.append("none")
    nw = int((want & inside).sum())
    return collections.Counter(lab), lab, nw, len(used)


for r in D["res"]:
    d, px = r["img"].astype(float), r["px"]
    stats = {}
    fl = mod._flat(d, px)
    found = mod._detect(d, px, lo, hi, asp, stats, flat=fl)
    found = [f for f in found if 20 < f[0] < 1004 and 20 < f[1] < 1004]
    cnt, lab, nw, nm = classify(found, r["centre"], px)
    print("off %6.0f  true defocus %7.1f  contrast %.5f  found %3d  wanted-in-view %3d matched %3d  P %.2f R %.2f  %s" % (
        r["off"], r["defocus_nm"], mod._contrast(d, px), len(found), nw, nm, nm / max(len(found), 1), nm / max(nw, 1), dict(cnt)))
