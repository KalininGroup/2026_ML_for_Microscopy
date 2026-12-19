import pickle, math, sys, collections
import numpy as np
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l4_seed%d.pkl" % seed, "rb"))
P = D["P"]; out = D["out"]; prm = D["params"]
lo, hi = prm["size_nm"]; a0, a1 = prm["aspect"]
tr = D["truth"]; ox, oy = tr["offset_nm"]
# returned positions are in skill frame; P x,y are (true - offset) i.e. skill frame
pos = np.array(out["positions_nm"])
cx, cy = tr["centre_nm"]
print("start centre", cx, cy)
T = np.array([[p["x"], p["y"], p["d"], p["asp"]] for p in P])
want = (T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= a0) & (T[:, 3] <= a1)
print("true particles in 7x7 um:", len(P), " wanted:", want.sum())
shapes = collections.Counter(p["shape"] + "/" + p["raw"]["population"] for p in P)
print(shapes)
# classify returns
used = set(); cls = []
for x, y in pos:
    dd = np.hypot(T[:, 0] - x, T[:, 1] - y)
    tol = 0.5 * T[:, 2] + 5
    ok = np.where((dd <= tol) & want)[0]
    ok = [j for j in ok if j not in used]
    if ok:
        j = min(ok, key=lambda j: dd[j]); used.add(j); cls.append(("match", j)); continue
    near = np.where(dd <= tol)[0]
    if len(near):
        j = min(near, key=lambda j: dd[j]); cls.append(("other", j))
    else:
        j = int(np.argmin(dd)); cls.append(("none", j))
cnt = collections.Counter(c[0] for c in cls)
print(cnt)
# among 'other': what are they
oth = collections.Counter()
for c, j in cls:
    if c == "other":
        p = P[j]
        dbin = "d<%d" % lo if T[j, 2] < lo else ("d>%d" % hi if T[j, 2] > hi else "d in")
        abin = "asp<%.1f" % a0 if T[j, 3] < a0 else ("asp>%.1f" % a1 if T[j, 3] > a1 else "asp in")
        oth[(p["shape"], dbin, abin if True else "")] += 1
for k, v in sorted(oth.items(), key=lambda kv: -kv[1]):
    print("  other:", k, v)
# aspect/size histogram of the 'other' with shape
print("distance of 'none' to nearest particle (nm):", np.percentile([np.hypot(T[j, 0] - x, T[j, 1] - y) for (c, j), (x, y) in zip(cls, pos) if c == "none"], [10, 25, 50, 75, 90]))
# true wanted particles: what do they look like
print("wanted shape/aspect:", collections.Counter(P[i]["shape"] for i in np.where(want)[0]))
w = np.where(want)[0]
print("wanted d percentiles", np.percentile(T[w, 2], [0, 25, 50, 75, 100]), "asp percentiles", np.percentile(T[w, 3], [0, 25, 50, 75, 100]))
for i in w[:3]:
    print(P[i]["raw"])
# all rods in window: widths
rods = [p for p in P if p["shape"] != "cube" and p["shape"] != "sphere"]
print("non-cube shapes:", collections.Counter(p["shape"] for p in P))
