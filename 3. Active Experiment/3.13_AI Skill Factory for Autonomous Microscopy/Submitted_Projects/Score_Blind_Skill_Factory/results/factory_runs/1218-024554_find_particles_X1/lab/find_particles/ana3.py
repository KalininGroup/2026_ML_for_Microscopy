import pickle
import sys
import collections
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"


def f1_of(det, P, asp, wanted, keep):
    used = set(); tp = 0; nfound = 0
    idxw = np.where(wanted)[0]
    for d in det[keep]:
        nfound += 1
        dist = np.hypot(P[idxw, 0] - d[0], P[idxw, 1] - d[1])
        for k in np.argsort(dist):
            i = idxw[k]
            if dist[k] > 0.5 * P[i, 2] + 5:
                break
            if i not in used:
                used.add(i); tp += 1
                break
    prec = tp / max(nfound, 1); rec = tp / max(len(idxw), 1)
    return nfound, tp, prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


for seed in [int(s) for s in sys.argv[1:]]:
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]
    ps = r["particles"]
    P = np.array([[p["x_nm"] - ox, p["y_nm"] - oy, float(p["equivalent_diameter_nm"])] for p in ps])
    asp = np.array([(p["size_nm"]["L"] / max(p["size_nm"].get("d", 1), 1e-6)) if "L" in p["size_nm"] else 1.0 for p in ps])
    mat = np.array([p["material"] for p in ps])
    cx, cy = r["truth"]["centre_nm"]
    inbox = (np.abs(P[:, 0] - cx) <= 3000) & (np.abs(P[:, 1] - cy) <= 3000)
    wanted = inbox & (P[:, 2] >= 40) & (P[:, 2] <= 120) & (asp >= 1) & (asp <= 1.6)
    det = np.array(r["out"]["detections"])
    inb = (np.abs(det[:, 0] - cx) <= 3000) & (np.abs(det[:, 1] - cy) <= 3000)
    print("seed", seed, "current rule:", f1_of(det, P, asp, wanted, inb & (det[:, 5] <= 120) & (det[:, 6] >= 40) & (det[:, 7] <= 1.6) & (det[:, 8] >= 1)))
    # composition of returned
    cur = inb & (det[:, 6] >= 40) & (det[:, 5] <= 120) & (det[:, 7] <= 1.6)
    comp = collections.Counter()
    for d in det[cur]:
        dist = np.hypot(P[:, 0] - d[0], P[:, 1] - d[1]); tol = 0.5 * P[:, 2] + 5
        c = np.where((dist <= tol) & inbox)[0]
        if len(c):
            j = c[np.argmin(dist[c] / tol[c])]
            comp[mat[j] + ("-wanted" if wanted[j] else "-other")] += 1
        else:
            comp["none"] += 1
    print("  composition of returned:", dict(comp))
    for T in [30, 33, 36, 38, 40, 42, 44, 46, 50]:
        for amax in [1.6, 1.4]:
            keep = inb & (det[:, 2] >= T) & (det[:, 2] <= 130) & (det[:, 3] <= amax)
            print("  eqd>=%d asp<=%.1f:" % (T, amax), ["%.2f" % v if isinstance(v, float) else v for v in f1_of(det, P, asp, wanted, keep)])
