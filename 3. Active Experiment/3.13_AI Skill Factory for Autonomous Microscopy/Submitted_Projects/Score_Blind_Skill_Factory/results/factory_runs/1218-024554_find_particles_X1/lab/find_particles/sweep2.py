import pickle, math
import numpy as np
D = pickle.load(open("results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/dump_108_124_242_7_11.pkl", "rb"))
PX = 2.9


def f1_of(seed, kpx, rel, a_rel):
    d = D[seed]; lo, hi = d["params"]["size_nm"]; a0, a1 = d["params"]["aspect"]
    ox, oy = d["off"]
    T = np.array([[t[0], t[1]] for t in d["truth"]])
    cx = 0.5 * (T[:, 0].min() + T[:, 0].max()); cy = 0.5 * (T[:, 1].min() + T[:, 1].max())
    tr = [t for t in d["truth"] if lo <= t[2] <= hi and a0 <= t[3] <= a1]
    m = max(kpx * PX, rel * lo); mh = max(kpx * PX, rel * hi)
    sel = [q for q in d["dets"] if lo - m <= q[2] <= hi + mh and a0 / (1 + a_rel) <= q[3] <= a1 * (1 + a_rel)
           and abs(q[0] + ox - cx) < 3000 and abs(q[1] + oy - cy) < 3000]
    used = set(); tp = 0
    for q in sel:
        x, y = q[0] + ox, q[1] + oy
        for i, t in enumerate(tr):
            if i not in used and math.hypot(t[0] - x, t[1] - y) <= 0.5 * t[2] + 5:
                used.add(i); tp += 1; break
    P = tp / len(sel) if sel else 0; R = tp / len(tr) if tr else 1
    return (2 * P * R / (P + R) if P + R else 0)


for kpx in (0, 0.5, 1.0, 1.5):
    for rel in (0.0, 0.1):
        for a_rel in (0.0, 0.1, 0.2):
            r = [f1_of(s, kpx, rel, a_rel) for s in D]
            print("kpx %.1f rel %.1f a_rel %.1f  mean %.3f min %.3f" % (kpx, rel, a_rel, np.mean(r), min(r)), ["%.3f" % x for x in r])
