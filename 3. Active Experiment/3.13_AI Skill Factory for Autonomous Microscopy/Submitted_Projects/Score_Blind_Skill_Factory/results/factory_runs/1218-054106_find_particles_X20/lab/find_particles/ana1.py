import pickle
import sys
import math
import numpy as np

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]
alo, ahi = d["params"]["aspect"]
tr = d["truth"]
dets = np.array(d["dets"], dtype=float)  # x, y, eqd, a, de, area, l, w, fill, depth
print("seed", seed, d["check"], "ndets", len(dets), "coverage", d["res"]["coverage"])
want = [t for t in tr if lo <= t["D"] <= hi and alo <= t["a"] <= ahi]
print("wanted", len(want))
# all truth kinds count
from collections import Counter
print(Counter([t["shape"] for t in tr]))
# for each wanted truth: nearest detection
print("--- wanted truth -> nearest detection (dist, eqd, a, l, w, fill, depth, de)")
nmiss_nodet = 0
for t in sorted(want, key=lambda t: -t["D"]):
    tol = 0.5 * t["D"] + 5
    dist = np.hypot(dets[:, 0] - t["x"], dets[:, 1] - t["y"])
    k = int(np.argmin(dist))
    near = np.where(dist <= tol)[0]
    s = t["size"]
    msg = "T D=%5.1f a=%5.1f L=%5.0f d=%5.1f " % (t["D"], t["a"], s.get("L", 0), s.get("d", s.get("a", 0)))
    if len(near) == 0:
        msg += " NO DET within tol %.0f (nearest %.0f nm)" % (tol, dist[k])
        nmiss_nodet += 1
    else:
        for k in near:
            q = dets[k]
            inw = (lo <= q[2] <= hi) and (alo / 1.2 <= q[3] <= ahi * 1.2)
            msg += " | det D=%5.1f a=%5.2f l=%5.0f w=%5.1f fill=%.2f dep=%5.1f de=%3.0f %s" % (q[2], q[3], q[6], q[7], q[8], q[9], q[4], "IN" if inw else "out")
    print(msg)
print("wanted without any detection within tol:", nmiss_nodet)
