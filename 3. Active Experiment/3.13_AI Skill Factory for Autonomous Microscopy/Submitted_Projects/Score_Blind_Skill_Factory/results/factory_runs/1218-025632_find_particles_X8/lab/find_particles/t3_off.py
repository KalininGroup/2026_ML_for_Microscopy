import importlib.util, math, sys
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import bench

SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("skill_try3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
a = np.load(LAB + "t3diag_403.npy").astype(float)
px = 3.49041504
n = a.shape[0]
cx, cy = -1313.492280544793, 1733.3427331779721
Pm = np.array([[-0.9958, 0.0912], [-0.0912, -0.9958]])
ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
big = [p for p in ps if p["equivalent_diameter_nm"] >= 40]
T = np.array([[p["x_nm"], p["y_nm"]] for p in big])
Dt = np.array([p["equivalent_diameter_nm"] for p in big])
tree = cKDTree(T)
objs, nall, mad = mod._detect(a, px, 40.0, 400.0, False, 1e9)
Q = np.array([[cr - (n - 1) / 2.0, cc - (n - 1) / 2.0] for cr, cc, dn, asp in objs])
D = np.array([dn for cr, cc, dn, asp in objs])
sel = D > 60
print("detections", len(Q), "with d>60:", sel.sum(), "true >=40nm:", len(T))


def score(scale, rot_deg, ox, oy, sel=sel):
    th = math.radians(rot_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    X = (-px * scale) * (R @ Pm.T @ Q[sel].T).T
    pos = X + np.array([cx + ox, cy + oy])
    dd, ii = tree.query(pos)
    return int((dd <= 0.5 * Dt[ii] + 5).sum())


best = (0, None)
for sc in (0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03):
    for rot in (-2, -1, 0, 1, 2):
        for oxx in range(-60, 61, 10):
            for oyy in range(-60, 61, 10):
                s = score(sc, rot, oxx, oyy)
                if s > best[0]:
                    best = (s, (sc, rot, oxx, oyy))
print("baseline (1,0,0,0):", score(1.0, 0, 0, 0), "best", best)
for sc in (0.98, 0.99, 1.0, 1.01, 1.02):
    b = max((score(sc, 0, oxx, oyy), oxx, oyy) for oxx in range(-60, 61, 10) for oyy in range(-60, 61, 10))
    print("scale", sc, "best (matches, ox, oy):", b)
