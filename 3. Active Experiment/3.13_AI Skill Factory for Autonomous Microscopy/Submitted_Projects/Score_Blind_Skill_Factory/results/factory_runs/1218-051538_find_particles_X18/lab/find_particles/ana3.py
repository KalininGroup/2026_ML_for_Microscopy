import math
import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"


def f1_of(pos, want):
    used = set(); tp = 0
    for q in pos:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - q[0], p["y"] - q[1]) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    pr = tp / len(pos) if len(pos) else 0.0
    rc = tp / len(want)
    return (2 * pr * rc / (pr + rc) if pr + rc else 0.0), tp, len(pos)


X0Y0 = [0.0, 0.0]


def variant(dets, prm, fore, dw, dlo, fillmin, amin_div, rod_only):
    lo, hi = prm["size_nm"]; alo, ahi = prm["aspect"]
    out = []
    for x, y, eqd, a, de, area, l, w, fill, depth in dets:
        if abs(x - X0Y0[0]) > 3000 or abs(y - X0Y0[1]) > 3000:
            continue
        ww = w - dw
        if a >= 1.8 and fill >= 0.55 and w / 2.936 >= 2.0:
            lc = l / fore
            D = (1.5 * ww * ww * lc) ** (1 / 3); asp = lc / max(ww, 1e-6); kind = "rod"
        elif fill >= 0.9 and w / 2.936 >= 6:
            D = 1.2407 * math.sqrt(area); asp = a; kind = "cube"
        else:
            D = math.sqrt(4 * area / math.pi); asp = a; kind = "sphere"
        if rod_only and alo >= 2 and kind != "rod":
            continue
        if not (lo * dlo <= D <= hi):
            continue
        if not (alo / amin_div <= asp <= ahi * 1.2):
            continue
        out.append((x, y))
    return out


seeds = [int(s) for s in sys.argv[1:]]
data = {s: pickle.load(open(LAB + "seed%d.pkl" % s, "rb")) for s in seeds}
configs = [
    ("base", dict(fore=0.866, dw=0, dlo=1.0, fillmin=0, amin_div=1.2, rod_only=False)),
    ("rod_only", dict(fore=0.866, dw=0, dlo=1.0, fillmin=0, amin_div=1.2, rod_only=True)),
    ("rod_only amin1.1", dict(fore=0.866, dw=0, dlo=1.0, fillmin=0, amin_div=1.1, rod_only=True)),
    ("rod_only amin1.0", dict(fore=0.866, dw=0, dlo=1.0, fillmin=0, amin_div=1.0, rod_only=True)),
    ("rod_only fore.93 amin1.2", dict(fore=0.93, dw=0, dlo=1.0, fillmin=0, amin_div=1.2, rod_only=True)),
    ("rod_only fore.93 amin1.0", dict(fore=0.93, dw=0, dlo=1.0, fillmin=0, amin_div=1.0, rod_only=True)),
    ("rod_only fore1 amin1.0", dict(fore=1.0, dw=0, dlo=1.0, fillmin=0, amin_div=1.0, rod_only=True)),
]
for name, cfg in configs:
    row = []
    for s in seeds:
        d = data[s]
        prm = d["params"]
        want = [p for p in d["truth"] if prm["size_nm"][0] <= p["D"] <= prm["size_nm"][1] and prm["aspect"][0] <= p["a"] <= prm["aspect"][1]]
        dets = np.array(d["res"]["detections"])
        X0Y0[0], X0Y0[1] = d["x0y0"][0] * 1e9, d["x0y0"][1] * 1e9
        f1, tp, nf = f1_of(variant(dets, prm, **cfg), want)
        row.append("%d: F1 %.3f (%d/%d of %d)" % (s, f1, tp, nf, len(want)))
    print("%-36s" % name, " | ".join(row))
