"""h2: breakdown of what try2 detects vs truth (seed 376 / 235)."""
import sys, pickle, math
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "h1_seed%d.pkl" % seed, "rb"))
ox, oy = d["offset"]; T = d["T"]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
dets = np.array(d["dets"])  # x, y, eqd, a, de, dA, L, W, dark
dets[:, 0] += ox; dets[:, 1] += oy
print("n true in box", len(T), "dets", len(dets))
want = [p for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
print("wanted", len(want))
from collections import Counter
print("shapes (all)", Counter(p[4] for p in T))
print("shapes (wanted)", Counter(p[4] for p in want))
# nearest detection for each wanted
rows = []
for p in want:
    dd = np.hypot(dets[:, 0] - p[0], dets[:, 1] - p[1])
    j = int(np.argmin(dd))
    tol = 0.5 * p[2] + 5
    rows.append((p, j, dd[j], tol))
print("wanted: nearest det within tol:", sum(1 for r in rows if r[2] <= r[3]), " within 2*tol:", sum(1 for r in rows if r[2] <= 2 * r[3]))
# by true-size bin: matched in position (any det), and whether det passes the class
def inwin(e, a):
    return lo - 2.94 <= e <= hi + 2.94 and alo <= a <= ahi
bins = [(0, 20), (20, 30), (30, 40), (40, 60), (60, 80), (80, 120), (120, 1e9)]
print("== wanted truth by D bin: n, pos-found (det within tol), found&inwin, median est eqd ratio")
for b0, b1 in bins:
    rr = [r for r in rows if b0 <= r[0][2] < b1]
    if not rr:
        continue
    pf = [r for r in rr if r[2] <= r[3]]
    pw = [r for r in pf if inwin(dets[r[1], 2], dets[r[1], 3])]
    est = [dets[r[1], 2] / r[0][2] for r in pf]
    print("D %4d-%4s: n %3d  pos-found %3d  also-in-window %3d  med est/true %.2f" % (b0, b1, len(rr), len(pf), len(pw), np.median(est) if est else -1))
print("== wanted missed (no det within tol): details true D, shape, aspect | nearest det eqd,a,dA,L,W,dark, dist")
miss = [r for r in rows if r[2] > r[3]]
for r in sorted(miss, key=lambda r: -r[0][2])[:25]:
    p = r[0]; q = dets[r[1]]
    print("  D %.0f %s asp %.2f | det eqd %.0f a %.2f dA %.0f L %.0f W %.0f dark %.1f dist %.0f (tol %.0f)" % (p[2], p[4], p[3], q[2], q[3], q[5], q[6], q[7], q[8], r[2], r[3]))
print("== wanted found in position but out of window / wrong aspect:")
bad = [r for r in rows if r[2] <= r[3] and not inwin(dets[r[1], 2], dets[r[1], 3])]
for r in sorted(bad, key=lambda r: -r[0][2])[:25]:
    p = r[0]; q = dets[r[1]]
    print("  D %.0f %s asp %.2f | det eqd %.0f a %.2f dA %.0f L %.0f W %.0f dark %.1f" % (p[2], p[4], p[3], q[2], q[3], q[5], q[6], q[7], q[8]))
# false positives: returned dets
ret = [i for i in range(len(dets)) if inwin(dets[i, 2], dets[i, 3]) and abs(dets[i, 0] - ox - d["x0y0"][0] * 1e9) <= 3000 and abs(dets[i, 1] - oy - d["x0y0"][1] * 1e9) <= 3000]
print("returned", len(ret))
tx = np.array([p[0] for p in T]); ty = np.array([p[1] for p in T])
fp = []
used = set()
for i in ret:
    dd = np.hypot(tx - dets[i, 0], ty - dets[i, 1])
    # match as grader: nearest wanted within tol
    ok = False
    for jj, p in enumerate(want):
        if jj not in used and math.hypot(p[0] - dets[i, 0], p[1] - dets[i, 1]) <= 0.5 * p[2] + 5:
            used.add(jj); ok = True; break
    if not ok:
        j = int(np.argmin(dd))
        fp.append((i, j, dd[j]))
print("false positives", len(fp))
cnt = Counter()
for i, j, dist in fp:
    p = T[j]
    tol = 0.5 * p[2] + 5
    near = dist <= 1.0 * tol
    cat = ("near" if near else "far") + ":" + p[4] + (":D<lo" if p[2] < lo else ":D>hi" if p[2] > hi else ":Dok") + (":asp>hi" if p[3] > ahi else ":aspok")
    cnt[cat] += 1
for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
    print("  ", v, k)
# est-eqd vs true D for fp near
print("== near FPs: true D vs est eqd (first 30)")
for i, j, dist in [f for f in fp if f[2] <= 0.5 * T[f[1]][2] + 5][:30]:
    p = T[j]; q = dets[i]
    print("  true D %.0f %s asp %.2f -> est eqd %.0f a %.2f dA %.0f L %.0f W %.0f" % (p[2], p[4], p[3], q[2], q[3], q[5], q[6], q[7]))
# far FPs: dA distribution
far = [f for f in fp if f[2] > 0.5 * T[f[1]][2] + 5]
print("far FP count", len(far), " dA median", np.median([dets[f[0], 5] for f in far]) if far else None, "dark median", np.median([dets[f[0], 8] for f in far]) if far else None)
