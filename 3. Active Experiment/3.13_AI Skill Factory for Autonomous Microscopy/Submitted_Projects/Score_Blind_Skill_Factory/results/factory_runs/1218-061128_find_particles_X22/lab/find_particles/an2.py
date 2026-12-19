"""an2: compact 20-60 nm capture: measured eqd vs true D by true shape, and F1 with alternative cube rules."""
import importlib.util
import math
import pickle
import sys

import numpy as np

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
OUT = BASE + "lab/find_particles/"
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("s0", BASE + "loop1/find_particles/try0/skill.py")
m0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m0)
c = pickle.load(open(OUT + "cap_%d.pkl" % seed, "rb"))
a = c["args"]
ox, oy = c["offset"]
T = c["truth"]
P = c["params"]


def f1_of(pos):
    ps = [p for p in T if P["size_nm"][0] <= p["D"] <= P["size_nm"][1] and P["aspect"][0] <= p["A"] <= P["aspect"][1]]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - (x + ox), p["y"] - (y + oy)) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0.0
    rec = tp / len(ps) if ps else 1.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), tp, len(pos), len(ps)


def run():
    return m0._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], True)


r = run()
print("baseline", f1_of(r["positions_nm"]), r["n_kinds"], r["rejected_by_cut"])
det = np.array(r["detections"])   # x, y, eqd, a, de, area, l, w, fill, depth
tx = np.array([p["x"] for p in T]); ty = np.array([p["y"] for p in T]); tD = np.array([p["D"] for p in T])
shape = np.array([p["shape"] for p in T])
rows = []
for d in det:
    dist = np.hypot(tx - (d[0] + ox), ty - (d[1] + oy))
    j = int(np.argmin(dist))
    if dist[j] <= 0.5 * tD[j] + 5 and 10 <= tD[j] <= 90:
        rows.append((d[2], tD[j], d[8], d[7], d[3], d[5], shape[j]))
for sh in sorted(set(shape)):
    q = [x for x in rows if x[6] == sh]
    if not q:
        continue
    ra = np.array([x[:6] for x in q], dtype=float)
    print(sh, "n", len(q), "measD/trueD median %.3f p10 %.3f p90 %.3f" % ((np.median(ra[:, 0] / ra[:, 1]),) + tuple(np.percentile(ra[:, 0] / ra[:, 1], [10, 90]))),
          "fill median %.2f" % np.median(ra[:, 2]), "w median %.1f" % np.median(ra[:, 3]))
    # area-based diameters
    sph = np.sqrt(4 * ra[:, 5] / math.pi) / ra[:, 1]
    print("   sqrt(4A/pi)/trueD median %.3f ; 1.2407*sqrt(A)/trueD median %.3f" % (np.median(sph), np.median(1.2407 * np.sqrt(ra[:, 5]) / ra[:, 1])))
print("true shapes in the wanted window:", {s: int(sum(1 for p in T if p["shape"] == s and P["size_nm"][0] <= p["D"] <= P["size_nm"][1] and P["aspect"][0] <= p["A"] <= P["aspect"][1])) for s in set(shape)})
# alternative: cube rule relaxed
orig = m0._classify
for fillmin, wmin in ((0.8, 5.0), (0.7, 5.0), (0.6, 4.0)):
    def cl(area, l, w, fill, pxn, fillmin=fillmin, wmin=wmin):
        aa = l / max(w, 1e-6)
        if aa >= m0.ROD_ELONGATION and fill >= m0.ROD_FILL and w / pxn >= 2.0:
            return orig(area, l, w, fill, pxn)
        if fill >= fillmin and w / pxn >= wmin and aa < 1.6:
            return m0.CUBE_D_OVER_SIDE * math.sqrt(area), aa, "cube"
        return math.sqrt(4.0 * area / math.pi), aa, "sphere"
    m0._classify = cl
    r2 = run()
    print("cube rule fill>=%.2f w>=%.0f px:" % (fillmin, wmin), f1_of(r2["positions_nm"]), r2["n_kinds"])
sys.stdout.flush()
