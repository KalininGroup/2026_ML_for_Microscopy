"""g1: raw detections (no gates) on saved tiles -> save; then sweep rod size model + gates offline (no twin)."""
import sys, importlib.util, pickle, math, itertools
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "e2_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=t[0], x=t[1].astype(float)) for t in d["tiles"]]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
ox, oy = d["offset"]; T = d["T"]; cx, cy = d["x0y0"]
want = [p for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
mod.RULE["rod_asp"] = 0.0; mod.RULE["l_max"] = 1e9; mod.SOL_MIN = 0.0; mod.SIZE_SCATTER = 1.0
res = mod._analyse(tiles, d["px"], 1024, cx, cy, (0.0, 1e9), (0.0, 1e9), debug=True)
D = np.array(res["detections"])   # x,y,eqd,a,de,dA,L,W,dark,sol
np.save(LAB + "g1_raw_seed%d.npy" % seed, D)
print("seed", seed, "raw dets", len(D), "want", len(want), d["params"])


def f1_of(pos, want):
    used, tp = set(), 0
    found = [(float(v[0]) + ox, float(v[1]) + oy) for v in pos]
    for x, y in found:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1
                break
    P = tp / len(found) if found else 0.0
    R = tp / len(want) if want else 1.0
    return (2 * P * R / (P + R) if P + R else 0.0), len(found), tp


# regression of W, L on true d, L for matched convex hits
rows = []
for p in want:
    tx, ty = p[0] - ox, p[1] - oy
    dist = np.hypot(D[:, 0] - tx, D[:, 1] - ty)
    j = int(np.argmin(dist))
    if dist[j] <= 0.5 * p[2] + 5 and D[j, 9] >= 0.92:
        dd = p[2] / (1.5 * p[3]) ** (1 / 3.0)
        rows.append((dd, p[3] * dd, D[j, 7], D[j, 6], D[j, 5]))
R = np.array(rows)
if len(R) > 3:
    for name, xi, yi in (("W vs d", 0, 2), ("L_m vs L", 1, 3)):
        a, b = np.polyfit(R[:, xi], R[:, yi], 1)
        print("  %s: slope %.2f intercept %.1f  (n=%d) resid sd %.1f" % (name, a, b, len(R), np.std(R[:, yi] - (a * R[:, xi] + b))))
    print("  mean W-d %.1f (sd %.1f), mean L_m-L %.1f (sd %.1f)" % ((R[:, 2] - R[:, 0]).mean(), (R[:, 2] - R[:, 0]).std(), (R[:, 3] - R[:, 1]).mean(), (R[:, 3] - R[:, 1]).std()))


def classify(r, asp_thr, sol_min, hw, hl, fk, lmax=600.0):
    dA, L, W, dark, sol = r[5], r[6], r[7], r[8], r[9]
    if L > lmax:
        return None
    asp = L / max(W, 1e-6)
    if asp > asp_thr:
        if sol < sol_min:
            return None
        dr = max(W - 2 * hw, 2.0)
        lr = max(L - 2 * hl, dr)
        return fk * (1.5 * dr * dr * lr) ** (1 / 3.0), lr / dr
    if dark < -1.5 and dA < 36:
        return 0.48 * dA, 1.0
    return 0.72 * dA, 1.0


print("  baseline rule (try2): ", end="")
pos = []
for r in D:
    mod.RULE["rod_asp"] = 1.6
    mod._N_NONCONVEX[0] = 0
    ca = mod._classify(r[5], r[6], r[7], r[8], r[9])
    if ca is None:
        continue
    if lo / 1.1 <= ca[0] <= hi * 1.1 and alo <= ca[1] <= ahi and abs(r[0] - cx * 1e9) < 3000 and abs(r[1] - cy * 1e9) < 3000:
        pos.append([r[0], r[1]])
mod.SOL_MIN = 0.9
print("F1 %.3f found %d matched %d / %d" % (*f1_of(pos, want)[:1], *f1_of(pos, want)[1:], len(want)) if False else f1_of(pos, want), "(sol gate off here)")

for asp_thr, sol_min, hw, hl, scat in itertools.product([1.6, 1.35], [0.9, 0.85], [11.0, 13.0], [14.0, 17.0], [1.1, 1.25]):
    pos = []
    for r in D:
        ca = classify(r, asp_thr, sol_min, hw, hl, 1.0)
        if ca is None:
            continue
        if lo / scat <= ca[0] <= hi * scat and alo <= ca[1] <= ahi and abs(r[0] - cx * 1e9) < 3000 and abs(r[1] - cy * 1e9) < 3000:
            pos.append([r[0], r[1]])
    f1, nf, tp = f1_of(pos, want)
    print("  asp>%.2f sol>=%.2f hw %.0f hl %.0f scat %.2f: found %3d matched %3d / %3d F1 %.3f" % (asp_thr, sol_min, hw, hl, scat, nf, tp, len(want), f1))
