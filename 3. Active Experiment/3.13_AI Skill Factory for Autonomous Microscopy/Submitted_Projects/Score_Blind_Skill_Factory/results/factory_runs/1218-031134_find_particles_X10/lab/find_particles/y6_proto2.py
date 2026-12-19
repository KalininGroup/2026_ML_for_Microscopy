"""Prototype 2: coarse fringe-energy detection, fine outline sizing (closing + fill) on one recorded frame."""
import importlib.util, pickle, sys, math
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1]); idx = int(sys.argv[2])
d = pickle.load(open(LAB + "y3_focus_%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]
amin, amax = d["params"]["aspect"]
inv = np.linalg.inv(np.array([[0.1086, 0.9941], [0.9941, -0.1086]]))
r = d["rec"][idx]
a = r["data"].astype(float); pix = r["pix"]; n = a.shape[0]
c = mod._flat(a, pix)
parts = d["particles"]
Pq = np.array([inv @ np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]]) / pix + (n - 1) / 2.0 for p in parts])
inside = (Pq.min(axis=1) > 25) & (Pq.max(axis=1) < n - 26)
want = [i for i, p in enumerate(parts) if inside[i] and lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
E = bp ** 2
se = float(np.clip(0.25 * lo / pix, 1.2, 4.0))
S = ndi.gaussian_filter(E, se)
S1 = ndi.gaussian_filter(E, 1.0)
med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med))
z = (S - med) / mad
pk = (z == ndi.maximum_filter(z, size=int(max(5, 0.8 * lo / pix)))) & (z > 6)
ys, xs = np.nonzero(pk)
noise1 = np.median(S1)
print("tile", n, "pix", pix, "se", se, "peaks", len(ys))
for thr_f, clos in [(0.3, 2), (0.2, 2), (0.3, 1), (0.15, 1)]:
    rows = []
    for y, x in zip(ys, xs):
        if min(x, y, n - 1 - x, n - 1 - y) < 25:
            continue
        w = int(0.75 * hi / pix) + 6
        y0, y1, x0, x1 = max(y - w, 0), min(y + w + 1, n), max(x - w, 0), min(x + w + 1, n)
        sub = S1[y0:y1, x0:x1]
        gy, gx = np.mgrid[y0:y1, x0:x1]
        near = (gx - x) ** 2 + (gy - y) ** 2 <= (0.5 * lo / pix + 2) ** 2
        ref = np.percentile(sub[near], 90) if near.any() else sub.max()
        m = sub > noise1 + thr_f * (ref - noise1)
        m = ndi.binary_closing(m, iterations=clos)
        m = ndi.binary_fill_holes(m)
        m = ndi.binary_opening(m, iterations=1)
        lab = label(m)
        l = lab[y - y0, x - x0]
        if l == 0:
            # nearest component
            dist, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
            l = lab[iy[y - y0, x - x0], ix[y - y0, x - x0]]
            if l == 0:
                continue
        rg = regionprops((lab == l).astype(np.uint8))[0]
        cy, cx = rg.centroid
        L = rg.axis_major_length / 1.1547 * pix; W = max(rg.axis_minor_length / 1.1547 * pix, 1e-6)
        eq = 1.2407 * math.sqrt(rg.area) * pix
        # nearest truth
        dd = np.hypot(Pq[:, 0] - (cx + x0), Pq[:, 1] - (cy + y0)) * pix
        j = int(np.argmin(dd)); p = parts[j]
        rows.append({"x": cx + x0, "y": cy + y0, "eq": eq, "asp": max(L / W, 1), "near": dd[j] <= 0.5 * p["eqd"] + 5, "j": j, "t": p["eqd"], "ta": p["asp"]})
    nr = [q for q in rows if q["near"]]
    X = np.array([[q["t"], q["eq"] / q["t"]] for q in nr])
    print("thr_f %.2f clos %d: ndet %d near %d" % (thr_f, clos, len(rows), len(nr)))
    for t_lo, t_hi in ((10, 25), (25, 40), (40, 60), (60, 90), (90, 130)):
        s = X[(X[:, 0] >= t_lo) & (X[:, 0] < t_hi)]
        if len(s):
            print("   true eqd %3d-%3d n %3d  measured/true pct10/50/90 %s" % (t_lo, t_hi, len(s), np.percentile(s[:, 1], [10, 50, 90]).round(2)))
    for lof, hif in ((1.0, 1.0), (0.9, 1.1), (0.8, 1.2)):
        ret = [q for q in rows if lo * lof <= q["eq"] <= hi * hif and q["asp"] <= amax * 1.3]
        used = set(); tp = 0
        for q in ret:
            dd = np.hypot(Pq[:, 0] - q["x"], Pq[:, 1] - q["y"]) * pix
            for j in np.argsort(dd)[:3]:
                if j in used or j not in want:
                    continue
                if dd[j] <= 0.5 * parts[j]["eqd"] + 5:
                    used.add(j); tp += 1; break
        prec = tp / max(len(ret), 1); rec = tp / len(want)
        print("   window %.1f-%.1f: returned %d matched %d prec %.2f rec %.2f f1 %.2f" % (lof, hif, len(ret), tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
