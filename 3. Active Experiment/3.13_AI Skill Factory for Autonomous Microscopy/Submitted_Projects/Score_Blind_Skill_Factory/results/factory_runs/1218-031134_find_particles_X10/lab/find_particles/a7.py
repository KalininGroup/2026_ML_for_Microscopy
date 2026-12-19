import sys, math, pickle
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import a4

seed = int(sys.argv[1])
d, params, allo, Q = a4.analyse(seed)
x0n, y0n = d["truth"]["centre_nm"]
tr_all = d["particles"]
tr = np.array([[p["x"], p["y"]] for p in tr_all]) - np.array([x0n, y0n])
dets = np.array([[o["x"] - x0n, o["y"] - y0n] for o in allo])


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def count(R, tol=15.0):
    p = dets[[o["area"] > 30 for o in allo]] @ R.T
    return sum(1 for x, y in p if np.min(np.hypot(tr[:, 0] - x, tr[:, 1] - y)) < tol)


best = max(((count(rot(math.radians(da))), da) for da in np.arange(-8, 8.01, 0.25)))
print("best extra rotation", best)
R = rot(math.radians(best[1]))
pd = dets @ R.T
lo, hi = params["size_nm"]
amin, amax = params["aspect"]
want = [i for i, p in enumerate(tr_all) if lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
print("wanted", len(want))
hit, rows = 0, []
for i in want:
    p = tr_all[i]
    dist = np.hypot(pd[:, 0] - tr[i, 0], pd[:, 1] - tr[i, 1])
    j = int(np.argmin(dist))
    if dist[j] < 0.5 * p["eqd"] + 5:
        hit += 1
        o = allo[j]
        rows.append((p["eqd"], o["eqd"], p["asp"], o["asp"], o["area"], o["depth"], p["shape"]))
print("wanted with a detection within tolerance (positions rotated optimally):", hit)
rows = np.array([r[:6] for r in rows])
if len(rows):
    print("eqd true/est ratio pct", np.percentile(rows[:, 1] / rows[:, 0], [10, 25, 50, 75, 90]).round(2))
    print("asp est - true pct", np.percentile(rows[:, 3] - rows[:, 2], [10, 25, 50, 75, 90]).round(2))
    print("some rows (eqd_t, eqd_e, asp_t, asp_e, area, depth)")
    for r in rows[:12]:
        print("  ", r.round(2))
# unmatched wanted: how big are they, what shape
miss = [tr_all[i] for i in want if np.min(np.hypot(pd[:, 0] - tr[i, 0], pd[:, 1] - tr[i, 1])) >= 0.5 * tr_all[i]["eqd"] + 5]
print("missed wanted:", len(miss), "eqd pct", np.percentile([p["eqd"] for p in miss], [10, 50, 90]).round(1) if miss else None)
print("shapes of wanted:", {s: sum(1 for i in want if tr_all[i]["shape"] == s) for s in set(tr_all[i]["shape"] for i in want)})
print("example truth", tr_all[want[0]])
# detections count by passing the filters
npass = sum(1 for o in allo if lo <= o["eqd"] <= hi and amin * 0.8 <= o["asp"] <= amax * 1.25)
print("n detections", len(allo), "pass filters", npass)
