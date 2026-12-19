import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
d = json.load(open(LAB + "exp32_s%d.json" % seed))
T = np.array(d["truth"])
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
needles = alo >= 2.0
W = T[(T[:, 2] >= lo) & (T[:, 2] <= hi) & (T[:, 3] >= alo) & (T[:, 3] <= ahi)]
keys = d["keys"]
C = np.array(d["cands"])
K = {k: C[:, i] for i, k in enumerate(keys)}


def f1_of(mask):
    idx = np.where(mask)[0]
    used = set(); tp = 0
    for k in idx:
        for i in range(len(W)):
            if i not in used and math.hypot(W[i, 0] - C[k, 0], W[i, 1] - C[k, 1]) <= 0.5 * W[i, 2] + 5:
                used.add(i); tp += 1; break
    p = tp / max(len(idx), 1); r = tp / len(W)
    return tp, len(idx), p, r, (2 * p * r / (p + r) if p + r else 0.0)

weak = K["weak"] > 0.5
if needles:
    asp_ok = K["aspect"] >= 0.8 * alo
else:
    asp_ok = K["aspect"] <= 1.25 * ahi
print("seed", seed, "wanted", len(W), "needles", needles)
print("base (grader window):", f1_of((K["eq"] >= lo) & (K["eq"] <= hi) & ~weak & asp_ok))
for a in (0.6, 0.7, 0.8, 0.9, 1.0):
    for b in (1.0, 1.2, 1.5):
        tp, n, p, r, f = f1_of((K["eq"] >= a * lo) & (K["eq"] <= b * hi) & ~weak & asp_ok)
        print("lo x%.1f hi x%.1f: tp %d n %d prec %.2f rec %.2f F1 %.3f" % (a, b, tp, n, p, r, f))
# aspect threshold scan
for amax in ((1.3, 1.6, 2.0, 99) if not needles else (2.0, 2.4, 3.0, 4.0)):
    asp = (K["aspect"] <= amax) if not needles else (K["aspect"] >= amax)
    print("aspect cut", amax, f1_of((K["eq"] >= lo) & (K["eq"] <= hi) & ~weak & asp))
# z-depth scan
for zc in (-5, -6, -7, -8, -10):
    print("z <", zc, f1_of((K["eq"] >= lo) & (K["eq"] <= hi) & ~weak & asp_ok & (K["z"] < zc)))
# est vs true for matched wanted
pairs = []
for i in range(len(W)):
    dd = np.hypot(C[:, 0] - W[i, 0], C[:, 1] - W[i, 1])
    k = int(np.argmin(dd))
    if dd[k] <= 0.5 * W[i, 2] + 5:
        pairs.append((W[i, 2], W[i, 3], C[k, 2], C[k, 4], float(K["weak"][k]), C[k, 8]))
pairs = np.array(pairs)
print("wanted with a candidate nearby: %d / %d ; weak among them %d" % (len(pairs), len(W), int(pairs[:, 4].sum())))
for a, b in ((lo, 1.25 * lo), (1.25 * lo, 1.6 * lo), (1.6 * lo, 2.2 * lo), (2.2 * lo, hi + 1)):
    s = (pairs[:, 0] >= a) & (pairs[:, 0] < b)
    if s.sum():
        print("true %.0f-%.0f n=%d est eq median %.1f q25 %.1f q75 %.1f ; est aspect median %.2f ; z median %.1f" % (
            a, b, s.sum(), np.median(pairs[s, 2]), np.percentile(pairs[s, 2], 25), np.percentile(pairs[s, 2], 75), np.median(pairs[s, 3]), np.median(pairs[s, 5])))
# the unwanted selected candidates: what are they?
selm = (K["eq"] >= lo) & (K["eq"] <= hi) & ~weak & asp_ok
cls = {"wanted": 0, "other_particle": 0, "nothing": 0}
sz_other = []
for k in np.where(selm)[0]:
    dd = np.hypot(T[:, 0] - C[k, 0], T[:, 1] - C[k, 1])
    jn = int(np.argmin(dd))
    if dd[jn] > 0.5 * T[jn, 2] + 5:
        cls["nothing"] += 1
    elif lo <= T[jn, 2] <= hi and alo <= T[jn, 3] <= ahi:
        cls["wanted"] += 1
    else:
        cls["other_particle"] += 1
        sz_other.append((T[jn, 2], T[jn, 3], C[k, 2]))
print(cls)
if sz_other:
    so = np.array(sz_other)
    print("other particle true size quantiles", np.percentile(so[:, 0], [10, 50, 90]).round(1), "aspect", np.percentile(so[:, 1], [10, 50, 90]).round(2))
