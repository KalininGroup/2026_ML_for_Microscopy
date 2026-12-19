import sys, math, pickle
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import a4

seed = int(sys.argv[1])
d, params, allo, Q = a4.analyse(seed)
x0n, y0n = d["truth"]["centre_nm"]
tp = np.array([[p["x"], p["y"]] for p in d["particles"]])
tw = np.array([p["eqd"] for p in d["particles"]])
# detections as offsets from the start-view centre (skill frame)
dets = np.array([[o["x"] - x0n, o["y"] - y0n] for o in allo if o["area"] > 30])
tr = tp - np.array([x0n, y0n])
print("n det", len(dets), "n truth", len(tr))
ang0 = math.atan2(Q[1, 0], Q[0, 0])


def count(R, shift=(0.0, 0.0), tol=20.0):
    p = dets @ R.T + np.array(shift)
    n = 0
    for x, y in p:
        if np.min(np.hypot(tr[:, 0] - x, tr[:, 1] - y)) < tol:
            n += 1
    return n


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


# Q is the applied map (dets already in Q-space). Scan an extra rotation about the origin.
res = []
for da in np.arange(-12, 12.01, 0.5):
    res.append((count(rot(math.radians(da))), da))
res.sort(reverse=True)
print("best extra rotations (count, deg):", res[:6])
print("count at 0:", count(np.eye(2)))
# also try mirror options
for name, M in (("flipx", np.diag([-1, 1])), ("flipy", np.diag([1, -1])), ("swap", np.array([[0, 1], [1, 0]])),
                ("-swap", np.array([[0, -1], [-1, 0]])), ("neg", -np.eye(2))):
    r2 = []
    for da in np.arange(-12, 12.01, 1.0):
        r2.append((count(rot(math.radians(da)) @ M), da))
    r2.sort(reverse=True)
    print(name, r2[:3])
