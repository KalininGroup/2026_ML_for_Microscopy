import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
d = json.load(open(LAB + "exp32_s%d.json" % seed))
p0 = np.array(d["p0"])
T = np.array(d["truth"])
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
W = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
keys = d["keys"]
C = np.array(d["cands"])
K = {k: C[:, i] for i, k in enumerate(keys)}
print("check", d["check"])
# residual rigid rotation: fit linear err vs position for candidates near ANY truth particle
dist = np.hypot(C[:, 0][:, None] - T[:, 0][None], C[:, 1][:, None] - T[:, 1][None])
j = dist.argmin(1); good = dist.min(1) < 60
dx = C[good, 0] - T[j[good], 0]; dy = C[good, 1] - T[j[good], 1]
q = C[good, :2] - p0
A = np.c_[np.ones(good.sum()), q[:, 0], q[:, 1]]
cx, *_ = np.linalg.lstsq(A, dx, rcond=None); cy, *_ = np.linalg.lstsq(A, dy, rcond=None)
print("n good", good.sum(), "dx = %.1f %+.4f x %+.4f y ; dy = %.1f %+.4f x %+.4f y" % (cx[0], cx[1], cx[2], cy[0], cy[1], cy[2]))
theta = 0.5 * (cy[1] - cx[2])
print("residual rotation %.4f rad = %.2f deg ; scale err %.4f" % (theta, math.degrees(theta), 0.5 * (cx[1] + cy[2])))
r = np.hypot(q[:, 0], q[:, 1])
e = np.hypot(dx, dy)
for a, b in [(0, 1000), (1000, 2000), (2000, 3000), (3000, 6000)]:
    s = (r >= a) & (r < b)
    if s.sum() > 3:
        print("r %d-%d n=%d median err %.1f" % (a, b, s.sum(), np.median(e[s])))
sel = (K["eq"] >= lo) & (K["eq"] <= hi) & (K["weak"] < 0.5)
print("selected by size/weak:", sel.sum())
