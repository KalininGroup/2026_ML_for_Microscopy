import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
d = json.load(open(LAB + "exp30_s%d.json" % seed))
T = np.array(d["truth"])            # x, y, deq, aspect (skill frame)
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
W = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
print("truth all", len(T), "wanted", len(W))
keys = d["keys"]
C = np.array(d["cands"])
K = {k: C[:, i] for i, k in enumerate(keys)}
p0 = None
print("n cands", len(C))
# 1. all candidates (any size): nearest ANY true particle within 60 nm, error vector vs position
dist = np.hypot(C[:, 0][:, None] - T[:, 0][None], C[:, 1][:, None] - T[:, 1][None])
j = dist.argmin(1)
dm = dist.min(1)
good = dm < 80
print("cands within 80 nm of any truth particle:", good.sum(), "of", len(C))
dx = C[good, 0] - T[j[good], 0]
dy = C[good, 1] - T[j[good], 1]
print("median err", np.median(dx), np.median(dy))
# linear fit of err vs position (frame error)
A = np.c_[np.ones(good.sum()), C[good, 0], C[good, 1]]
cx, *_ = np.linalg.lstsq(A, dx, rcond=None)
cy, *_ = np.linalg.lstsq(A, dy, rcond=None)
print("dx = %.1f + %.4f x + %.4f y" % tuple(cx))
print("dy = %.1f + %.4f x + %.4f y" % tuple(cy))
# error vs distance from centre
r = np.hypot(C[good, 0] - np.median(C[:, 0]), C[good, 1] - np.median(C[:, 1]))
for lo_r, hi_r in [(0, 1000), (1000, 2000), (2000, 3000), (3000, 5000)]:
    s = (r >= lo_r) & (r < hi_r)
    if s.sum() > 3:
        print("r %d-%d n=%d median |err| %.1f  mean |err| %.1f" % (lo_r, hi_r, s.sum(), np.median(np.hypot(dx[s], dy[s])), np.mean(np.hypot(dx[s], dy[s]))))
# 2. recall of wanted by candidates (any size) within tolerance
tol = 0.5 * W[:, 2] + 5
dW = np.hypot(W[:, 0][:, None] - C[:, 0][None], W[:, 1][:, None] - C[:, 1][None])
hit = (dW <= tol[:, None]).any(1)
print("wanted with any candidate within tol: %d / %d" % (hit.sum(), len(W)))
# for wanted: nearest candidate error distribution
dn = dW.min(1)
print("nearest candidate dist to wanted: quantiles", np.percentile(dn, [10, 25, 50, 75, 90]).round(1))
# 3. size estimate vs true size for the matched
sel = (C[:, 2] >= lo) & (C[:, 2] <= hi)
print("selected by size", sel.sum())
ii = np.where(hit)[0]
for wi in range(len(W)):
    pass
# per matched pair: true eq vs est eq
pairs = []
for wi in range(len(W)):
    k = np.argmin(dW[wi])
    if dW[wi, k] <= tol[wi]:
        pairs.append((W[wi, 2], C[k, 2], C[k, 8], C[k, 9]))
pairs = np.array(pairs)
print("pairs", len(pairs))
for a, b in [(40, 50), (50, 65), (65, 85), (85, 120)]:
    s = (pairs[:, 0] >= a) & (pairs[:, 0] < b)
    if s.sum():
        print("true %d-%d n=%d est median %.1f  q25 %.1f q75 %.1f" % (a, b, s.sum(), np.median(pairs[s, 1]), np.percentile(pairs[s, 1], 25), np.percentile(pairs[s, 1], 75)))
print("z of wanted-matching cands: median", np.median(pairs[:, 2]), " z of all cands median", np.median(C[:, 8]))
# 4. truth size distribution of all particles in the box
print("truth all sizes quantiles", np.percentile(T[:, 2], [5, 25, 50, 75, 95]).round(1))
print("truth aspect>1.6:", (T[:, 3] > 1.6).sum(), " size<lo:", (T[:, 2] < lo).sum(), " size>hi:", (T[:, 2] > hi).sum())
# of the unmatched selected candidates, what are they?
selidx = np.where(sel & (C[:, 4] <= 1.25 * ahi) & (C[:, 9] < 0.5))[0]
print("selected", len(selidx))
cls = {"wanted": 0, "other_size_or_aspect": 0, "nothing_near": 0}
for k in selidx:
    jn = dist[k].argmin()
    if dist[k, jn] > 0.5 * T[jn, 2] + 5:
        cls["nothing_near"] += 1
    elif lo <= T[jn, 2] <= hi and alo <= T[jn, 3] <= ahi:
        cls["wanted"] += 1
    else:
        cls["other_size_or_aspect"] += 1
print(cls)
