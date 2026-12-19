import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "seed%d.pkl" % seed, "rb"))
prm = d["params"]
lo, hi = prm["size_nm"]
alo, ahi = prm["aspect"]
tp = d["truth"]
want = [p for p in tp if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
dets = np.array(d["res"]["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
pos = np.array(d["res"]["positions_nm"])
print("SEED", seed, prm, d["check"], "n_kinds", d["res"]["n_kinds"])
rat = {}
for p in want:
    dd = np.hypot(dets[:, 0] - p["x"], dets[:, 1] - p["y"])
    tol = 0.5 * p["D"] + 5
    c = np.nonzero(dd <= tol)[0]
    key = p["shape"]
    r = rat.setdefault(key, dict(n=0, nodet=0, lowD=[], hiD=[], ok=[], asp=[]))
    r["n"] += 1
    if len(c) == 0:
        r["nodet"] += 1
        continue
    j = c[np.argmin(dd[c])]
    r["ok" if lo <= dets[j, 2] <= hi else ("lowD" if dets[j, 2] < lo else "hiD")].append((p["D"], dets[j, 2], dets[j, 3], dets[j, 8]))
for k, r in rat.items():
    print(k, "n", r["n"], "nodet", r["nodet"], "ok", len(r["ok"]), "lowD", len(r["lowD"]), "hiD", len(r["hiD"]))
    for name in ("ok", "lowD", "hiD"):
        if r[name]:
            a = np.array(r[name])
            print("   %s: true D mean %.1f, measured D mean %.1f, ratio %.2f, meas aspect %.2f fill %.2f" % (name, a[:, 0].mean(), a[:, 1].mean(), (a[:, 1] / a[:, 0]).mean(), a[:, 2].mean(), a[:, 3].mean()))
# FP summary by nearest true particle's class and D
used = set()
fp = []
for q in pos:
    hit = False
    for i, p in enumerate(want):
        if i in used:
            continue
        if np.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
            used.add(i); hit = True
            break
    if not hit:
        dd = np.array([np.hypot(p["x"] - q[0], p["y"] - q[1]) for p in tp])
        i = int(np.argmin(dd))
        jj = int(np.argmin(np.hypot(dets[:, 0] - q[0], dets[:, 1] - q[1])))
        fp.append((tp[i]["D"], tp[i]["a"], dd[i] <= 0.5 * tp[i]["D"] + 5, dets[jj, 8], dets[jj, 2], tp[i]["shape"]))
print("FP total", len(fp), "on a real particle of other size/class:", sum(1 for f in fp if f[2]))
lowfill = [f for f in fp if f[3] < 0.55]
print("FP with fill<0.55:", len(lowfill), "of which on a real particle:", sum(1 for f in lowfill if f[2]))
print("FP true D near edge (within 20% of window):", sum(1 for f in fp if f[2] and (f[0] < lo or f[0] > hi) and (f[0] > lo * 0.75 and f[0] < hi * 1.25)))
# matched fill distribution
fm = [dets[np.argmin(np.hypot(dets[:, 0] - p["x"], dets[:, 1] - p["y"])), 8] for p in want]
print("fill of wanted-nearest detections: <0.55: %d of %d" % (sum(1 for f in fm if f < 0.55), len(fm)))
