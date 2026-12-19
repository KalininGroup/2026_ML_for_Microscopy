"""Offline analysis of l6_s16.pkl: for each wanted true particle, is there a detection, and how good is its size?"""
import math
import pickle
import sys

import numpy as np

SEED = int(sys.argv[1])
d = pickle.load(open("results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/l6_s%d.pkl" % SEED, "rb"))
P = d["params"]; ox, oy = d["ox"], d["oy"]
res = d["res"]
det = np.array(res["detections"])  # x, y, eqd, a, de, dA, L, W, dark  (skill frame, nm)
print("n det", len(det))
ps = d["particles"]
# true in skill frame
tx = np.array([p["x"] - ox for p in ps]); ty = np.array([p["y"] - oy for p in ps])
D = np.array([p["D"] for p in ps]); A = np.array([p["asp"] for p in ps])
kind = [p["kind"] for p in ps]
want = (D >= P["size_nm"][0]) & (D <= P["size_nm"][1]) & (A >= P["aspect"][0]) & (A <= P["aspect"][1])
print("wanted", want.sum(), "of", len(ps))
# detections vs wanted truth
rows = []
for i in np.nonzero(want)[0]:
    dd = np.hypot(det[:, 0] - tx[i], det[:, 1] - ty[i])
    j = int(np.argmin(dd))
    tol = 0.5 * D[i] + 5
    rows.append((i, dd[j], tol, j))
rows = np.array(rows)
hit = rows[:, 1] <= rows[:, 2]
print("wanted with any detection within tol:", hit.sum(), "/", len(rows))
# for hits: est eqd / true D, aspect
import collections
bins = [40, 50, 60, 80, 120.1]
for lo, hi in zip(bins[:-1], bins[1:]):
    sel = [(r, D[int(r[0])]) for r in rows if lo <= D[int(r[0])] < hi]
    n = len(sel); h = sum(1 for r, _ in sel if r[1] <= r[2])
    inw = sum(1 for r, _ in sel if r[1] <= r[2] and P["size_nm"][0] <= det[int(r[3]), 2] <= P["size_nm"][1] and P["aspect"][0] <= det[int(r[3]), 3] <= P["aspect"][1])
    print("D %3d-%3d: wanted %3d, detection within tol %3d, detection also classified in window %3d" % (lo, hi, n, h, inw))
print("kinds of wanted:", collections.Counter([kind[i] for i in np.nonzero(want)[0]]))
# size estimate vs truth among hits
est = []
for r in rows:
    if r[1] <= r[2]:
        i = int(r[0]); j = int(r[3])
        est.append((D[i], det[j, 2], det[j, 3], det[j, 5], det[j, 6], det[j, 7], det[j, 8], kind[i], A[i]))
est = np.array(est, dtype=object)
if len(est):
    r = np.array([e[1] / e[0] for e in est])
    print("est eqd / true D among hits: median %.2f, q25 %.2f, q75 %.2f" % (np.median(r), np.percentile(r, 25), np.percentile(r, 75)))
    for kd in sorted(set(e[7] for e in est)):
        rr = np.array([e[1] / e[0] for e in est if e[7] == kd]); print("  ", kd, len(rr), "median ratio %.2f" % np.median(rr))
    # worst: print few misclassified
    print("missed-in-window examples (trueD, est eqd, est asp, dA, L, W, dark, kind, true asp):")
    k = 0
    for e in est:
        if not (P["size_nm"][0] <= e[1] <= P["size_nm"][1] and P["aspect"][0] <= e[2] <= P["aspect"][1]):
            print("  %.0f %.0f %.2f dA %.0f L %.0f W %.0f dark %.1f %s %.2f" % (e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7], e[8]))
            k += 1
            if k >= 14: break
# unmatched wanted without detection: kinds / sizes
nod = [int(r[0]) for r in rows if r[1] > r[2]]
print("wanted without detection: n", len(nod), "median D %.0f" % np.median(D[nod]), collections.Counter([kind[i] for i in nod]))
# returned positions: precision
pos = np.array(res["positions_nm"])
good = 0; bad = []
for x, y in pos:
    dd = np.hypot(tx + 0 - (x + ox) , ty - (y + oy))
    # note positions are in skill frame already; tx includes ox offset -> compare without offset
for x, y in pos:
    dd = np.hypot(tx - x, ty - y)
    j = int(np.argmin(dd))
    if dd[j] <= 0.5 * D[j] + 5 and want[j]:
        good += 1
    else:
        bad.append((dd[j], D[j], A[j], kind[j], bool(want[j])))
print("returned", len(pos), "good", good)
cnt = collections.Counter()
for b in bad:
    if b[0] <= 0.5 * b[1] + 5:
        cnt["real particle, other class: D%s asp%s" % ("<lo" if b[1] < P["size_nm"][0] else (">hi" if b[1] > P["size_nm"][1] else "ok"), "<lo" if b[2] < P["aspect"][0] else (">hi" if b[2] > P["aspect"][1] else "ok"))] += 1
    else:
        cnt["no true particle near"] += 1
print(cnt)
