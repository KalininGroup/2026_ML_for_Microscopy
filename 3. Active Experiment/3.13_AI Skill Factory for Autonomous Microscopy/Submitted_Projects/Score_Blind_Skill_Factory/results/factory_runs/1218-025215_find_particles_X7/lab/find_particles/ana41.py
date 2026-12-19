import json, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
d = json.load(open(LAB + "exp41_s%s.json" % sys.argv[1]))
lo, hi = d["params"]["size_nm"]
alo, ahi = d["params"]["aspect"]
T = np.array(d["truth"])            # x, y, eq, aspect
K = d["keys"]
C = np.array(d["cands"])
ix = {k: i for i, k in enumerate(K)}
wanted = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
print("truth total", len(T), "wanted", len(wanted), "candidates", len(C), "returned", len(d["positions"]))
print("true particle aspect quantiles (all)", np.percentile(T[:, 3], [10, 50, 90]).round(2), "eq", np.percentile(T[:, 2], [10, 50, 90]).round(1))
print("wanted eq", np.percentile(wanted[:, 2], [10, 50, 90]).round(1), "aspect", np.percentile(wanted[:, 3], [10, 50, 90]).round(2))
# candidate recall for wanted particles
tol = lambda eq: 0.5 * eq + 5.0
rows = []
for w in wanted:
    dist = np.hypot(C[:, ix["x"]] - w[0], C[:, ix["y"]] - w[1])
    j = int(np.argmin(dist))
    ok = dist[j] <= tol(w[2])
    rows.append((w[2], w[3], dist[j], ok, C[j, ix["eq"]], C[j, ix["aspect"]], C[j, ix["z"]], C[j, ix["weak"]]))
rows = np.array(rows, dtype=float)
print("wanted with a candidate in tolerance: %d / %d" % (int(rows[:, 3].sum()), len(rows)))
for r in rows[rows[:, 3] > 0]:
    print("true eq %.0f asp %.1f | dist %.0f cand eq %.0f asp %.1f z %.1f weak %d" % (r[0], r[1], r[2], r[4], r[5], r[6], r[7]))
print("wanted WITHOUT candidate: distances (nm)", np.sort(rows[rows[:, 3] == 0][:, 2]).round(0)[:30])
# returned positions: matched or not
P = np.array(d["positions"])
n_ok = 0
for p in P:
    dist = np.hypot(T[:, 0] - p[0], T[:, 1] - p[1])
    j = int(np.argmin(dist))
    t = T[j]
    good = dist[j] <= tol(t[2]) and lo <= t[2] <= hi and alo <= t[3] <= ahi
    n_ok += good
print("returned matched (my definition)", n_ok, "of", len(P))
# selected candidate details
sel = []
for c in C:
    if abs(c[ix["x"]] - d["p0"][0]) > 3000 or abs(c[ix["y"]] - d["p0"][1]) > 3000:
        pass
pp = {(round(p[0], 3), round(p[1], 3)) for p in d["positions"]}
print("selected candidates: eq, aspect, z, d_area, true nearest (eq, aspect, dist), matched")
for c in C:
    if (round(c[ix["x"]], 3), round(c[ix["y"]], 3)) in pp:
        dist = np.hypot(T[:, 0] - c[ix["x"]], T[:, 1] - c[ix["y"]])
        j = int(np.argmin(dist)); t = T[j]
        good = dist[j] <= tol(t[2]) and lo <= t[2] <= hi and alo <= t[3] <= ahi
        print("eq %.0f asp %.1f z %.1f | true eq %.0f asp %.1f dist %.0f %s" % (c[ix["eq"]], c[ix["aspect"]], c[ix["z"]], t[2], t[3], dist[j], "OK" if good else "--"))
