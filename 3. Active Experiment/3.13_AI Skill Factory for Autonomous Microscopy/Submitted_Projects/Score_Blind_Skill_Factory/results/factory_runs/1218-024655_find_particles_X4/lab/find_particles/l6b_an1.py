"""Offline analysis of l6b_s<seed>.pkl: for each wanted true particle, is there a detection within tolerance, and how
do the estimated eqd / aspect compare with the truth. Detection columns: x, y, eqd, a, de, dA, L, W, dark."""
import collections
import pickle
import sys

import numpy as np

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
PFX = "l6b"
args = sys.argv[1:]
if args and not args[0].isdigit():
    PFX = args[0]; args = args[1:]
for SEED in [int(s) for s in args]:
    d = pickle.load(open(LAB + PFX + "_s%d.pkl" % SEED, "rb"))
    P = d["params"]; ox, oy = d["ox"], d["oy"]
    det = np.array(d["res"]["detections"])
    ps = d["particles"]
    tx = np.array([p["x"] - ox for p in ps]); ty = np.array([p["y"] - oy for p in ps])
    D = np.array([p["D"] for p in ps]); A = np.array([p["asp"] for p in ps])
    kind = [p["kind"] for p in ps]
    want = (D >= P["size_nm"][0]) & (D <= P["size_nm"][1]) & (A >= P["aspect"][0]) & (A <= P["aspect"][1])
    print("=== seed", SEED, P, "wanted", int(want.sum()), "of", len(ps), "detections", len(det), "check", d["det"])
    print(" kinds of wanted:", collections.Counter([kind[i] for i in np.nonzero(want)[0]]))
    rows = []
    for i in np.nonzero(want)[0]:
        dd = np.hypot(det[:, 0] - tx[i], det[:, 1] - ty[i])
        j = int(np.argmin(dd))
        rows.append((i, dd[j], 0.5 * D[i] + 5, j))
    nhit = 0; nin = 0; cat = collections.Counter()
    ratio = []
    for (i, dist, tol, j) in rows:
        if dist > tol:
            cat["no detection within tol"] += 1
            continue
        nhit += 1
        e = det[j]
        inwin = (P["size_nm"][0] <= e[2] <= P["size_nm"][1]) and (P["aspect"][0] <= e[3] <= P["aspect"][1])
        if inwin:
            nin += 1
            continue
        ratio.append((D[i], e[2], A[i], e[3], e[5], e[6], e[7], kind[i]))
        sz = "size ok" if P["size_nm"][0] <= e[2] <= P["size_nm"][1] else ("size<lo" if e[2] < P["size_nm"][0] else "size>hi")
        asp = "asp ok" if P["aspect"][0] <= e[3] <= P["aspect"][1] else ("asp<lo" if e[3] < P["aspect"][0] else "asp>hi")
        cat["detected, outside window: %s, %s" % (sz, asp)] += 1
    print(" wanted:", len(rows), " detection within tol:", nhit, " also inside window (strict est):", nin)
    for k, v in cat.most_common():
        print("   ", k, v)
    # est / true among hits
    est = []
    for (i, dist, tol, j) in rows:
        if dist <= tol:
            e = det[j]
            est.append((D[i], e[2], A[i], e[3], kind[i]))
    est_arr = np.array([[a, b, c, dd] for a, b, c, dd, _ in est])
    if len(est_arr):
        r = est_arr[:, 1] / est_arr[:, 0]
        print(" est eqd / true D (hits): median %.2f q25 %.2f q75 %.2f" % (np.median(r), np.percentile(r, 25), np.percentile(r, 75)))
        for kd in sorted(set(e[4] for e in est)):
            sel = np.array([[a, b, c, dd] for a, b, c, dd, k in est if k == kd])
            print("   ", kd, len(sel), "median est/true D %.2f; median est aspect %.2f, true aspect median %.2f" % (
                np.median(sel[:, 1] / sel[:, 0]), np.median(sel[:, 3]), np.median(sel[:, 2])))
        # by true D bins
        for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 200)):
            s = [(a, b, c, dd) for a, b, c, dd, _ in est if lo <= a < hi]
            if s:
                s = np.array(s)
                print("    true D %3d-%3d: n %3d  est/true median %.2f q25 %.2f q75 %.2f | true asp med %.1f est asp med %.1f" % (
                    lo, hi, len(s), np.median(s[:, 1] / s[:, 0]), np.percentile(s[:, 1] / s[:, 0], 25),
                    np.percentile(s[:, 1] / s[:, 0], 75), np.median(s[:, 2]), np.median(s[:, 3])))
    # wanted with no detection: sizes
    nod = [int(r[0]) for r in rows if r[1] > r[2]]
    if nod:
        print(" wanted w/o detection: n %d, true D median %.0f, true aspect median %.1f, kinds %s" % (
            len(nod), np.median(D[nod]), np.median(A[nod]), collections.Counter([kind[i] for i in nod])))
        print("   by true D:", np.histogram(D[nod], bins=[0, 15, 20, 30, 40, 60, 80, 200])[0].tolist(),
              " all wanted by D:", np.histogram(D[want], bins=[0, 15, 20, 30, 40, 60, 80, 200])[0].tolist())
        print("   by true aspect:", np.histogram(A[nod], bins=[0, 1.6, 3, 4, 6, 10, 20, 100])[0].tolist(),
              " all wanted:", np.histogram(A[want], bins=[0, 1.6, 3, 4, 6, 10, 20, 100])[0].tolist())
        # nearest detection of unmatched wanted: how far, and size
        dist_nn = np.array([r[1] for r in rows if r[1] > r[2]])
        print("   nearest detection distance (nm) of the unmatched wanted: q10 %.0f q50 %.0f q90 %.0f" % tuple(np.percentile(dist_nn, [10, 50, 90])))
    # returned precision breakdown
    pos = np.array(d["res"]["positions_nm"]) - np.array([0, 0])
    # positions are absolute stage nm in the skill frame? compare with truth in the same frame
    good = 0; cnt = collections.Counter()
    for x, y in pos:
        dd = np.hypot(tx - x, ty - y); j = int(np.argmin(dd))
        if dd[j] <= 0.5 * D[j] + 5:
            if want[j]:
                good += 1
            else:
                cnt["real particle, other class: D%s asp%s" % (
                    "<lo" if D[j] < P["size_nm"][0] else (">hi" if D[j] > P["size_nm"][1] else "ok"),
                    "<lo" if A[j] < P["aspect"][0] else (">hi" if A[j] > P["aspect"][1] else "ok"))] += 1
        else:
            cnt["no true particle near"] += 1
    print(" returned", len(pos), "good", good, dict(cnt))
