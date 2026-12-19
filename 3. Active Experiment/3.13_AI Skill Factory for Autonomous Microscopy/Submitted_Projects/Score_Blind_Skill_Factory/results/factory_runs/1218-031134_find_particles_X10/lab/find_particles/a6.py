import sys, math, pickle
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import a4

seed = int(sys.argv[1])
d, big, pix, cals = a4.load(seed)
d, params, allo, Q = a4.analyse(seed)
x0n, y0n = d["truth"]["centre_nm"]
tr = np.array([[p["x"], p["y"]] for p in d["particles"]]) - np.array([x0n, y0n])
dets = np.array([[o["x"] - x0n, o["y"] - y0n] for o in allo if o["area"] > 30])


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def count(R, tol=15.0):
    p = dets @ R.T
    return sum(1 for x, y in p if np.min(np.hypot(tr[:, 0] - x, tr[:, 1] - y)) < tol)


best = max(((count(rot(math.radians(da))), da) for da in np.arange(-10, 10.01, 0.25)))
print("best extra rot", best)
dq = best[1]
Qt = rot(math.radians(dq)) @ Q
A, scs, Sg = a4.mod._axes(a4.mod._binn(big, 4), cals[1:3], 1000.0, pix * 4)
for i, nm in enumerate("xy"):
    v = Qt @ (-Sg[:, i])      # specimen-frame direction of the apparent stage move
    print("stage", nm, "move -> specimen-frame angle deg", round(math.degrees(math.atan2(v[1], v[0])), 2),
          "length (gain)", round(float(np.hypot(*v)) * pix * 4 / 1000.0, 3))
v0 = Q @ (-Sg[:, 0]); v1 = Q @ (-Sg[:, 1])
print("polar Q axes angles", math.degrees(math.atan2(v0[1], v0[0])), math.degrees(math.atan2(v1[1], v1[0])))
