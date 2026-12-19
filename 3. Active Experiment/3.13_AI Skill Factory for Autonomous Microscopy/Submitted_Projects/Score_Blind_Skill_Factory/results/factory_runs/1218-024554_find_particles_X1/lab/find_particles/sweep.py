import pickle, math, itertools
import numpy as np
D = pickle.load(open("results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/dump_108_124_242_7_11.pkl", "rb"))


def f1_of(seed, fl, fh, al, ah):
    d = D[seed]; lo, hi = d["params"]["size_nm"]; a0, a1 = d["params"]["aspect"]
    ox, oy = d["off"]
    tr = [t for t in d["truth"] if lo <= t[2] <= hi and a0 <= t[3] <= a1]
    sel = [q for q in d["dets"] if lo * fl <= q[2] <= hi * fh and a0 * al <= q[3] <= a1 * ah and abs(q[0] - 0) < 1e9]
    used = set(); tp = 0
    for q in sel:
        x, y = q[0] + ox, q[1] + oy
        for i, t in enumerate(tr):
            if i not in used and math.hypot(t[0] - x, t[1] - y) <= 0.5 * t[2] + 5:
                used.add(i); tp += 1; break
    P = tp / len(sel) if sel else 0; R = tp / len(tr) if tr else 1
    return (2 * P * R / (P + R) if P + R else 0), len(sel), tp, len(tr)


print("baseline")
for s in D:
    print(s, D[s]["params"], ["%.3f" % x if isinstance(x, float) else x for x in f1_of(s, 1, 1, 1, 1)])
print("sweep size window factors (fl, fh) with aspect factors (al, ah)")
best = []
for fl in (1.0, 0.9, 0.8, 0.7, 0.6):
    for fh in (1.0, 1.1, 1.2, 1.3):
        for al in (1.0, 0.9, 0.8, 0.7):
            for ah in (1.0, 1.2, 1.5):
                r = [f1_of(s, fl, fh, al, ah)[0] for s in D]
                best.append((np.mean(r), min(r), fl, fh, al, ah, r))
best.sort(key=lambda x: -x[1])
for b in best[:12]:
    print("mean %.3f min %.3f fl %.1f fh %.1f al %.1f ah %.1f" % b[:6], ["%.3f" % x for x in b[6]])
print("keys per seed:", {s: len(D[s]['dets']) for s in D})
