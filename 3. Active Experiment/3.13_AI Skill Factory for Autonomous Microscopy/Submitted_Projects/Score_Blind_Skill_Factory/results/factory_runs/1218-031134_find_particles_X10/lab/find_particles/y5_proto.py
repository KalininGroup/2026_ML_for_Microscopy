"""Prototype: fringe-energy detector + sizing on a recorded single frame (y3 through-focus, one defocus)."""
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
print("true defocus", r["true_defocus"])
c = mod._flat(a, pix)
parts = d["particles"]
Pq = []
for p in parts:
    pos = np.array([p["x"] - d["start"][0], p["y"] - d["start"][1]])
    q = inv @ pos / pix + (n - 1) / 2.0
    Pq.append(q)
Pq = np.array(Pq)
inside = (Pq.min(axis=1) > 25) & (Pq.max(axis=1) < n - 26)
want = [i for i, p in enumerate(parts) if inside[i] and lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
print("wanted in tile", len(want), "all in tile", int(inside.sum()))
for se_f, zk, frac in [(0.25, 5, 0.5), (0.25, 6, 0.5), (0.35, 6, 0.5), (0.25, 6, 0.35)]:
    se = float(np.clip(se_f * lo / pix, 1.2, 4.0))
    bp = ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 4.0)
    S = ndi.gaussian_filter(bp ** 2, se)
    med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med))
    z = (S - med) / mad
    pk = (z == ndi.maximum_filter(z, size=int(max(5, 0.8 * lo / pix)))) & (z > zk)
    ys, xs = np.nonzero(pk)
    dets = []
    for y, x in zip(ys, xs):
        if min(x, y, n - 1 - x, n - 1 - y) < 25:
            continue
        w = int(1.6 * hi / pix / 2) + 3
        y0, y1, x0, x1 = max(y - w, 0), min(y + w + 1, n), max(x - w, 0), min(x + w + 1, n)
        sub = S[y0:y1, x0:x1]
        m = sub > frac * S[y, x]
        lab = label(m)
        l = lab[y - y0, x - x0]
        if l == 0:
            continue
        reg = regionprops((lab == l).astype(np.uint8))[0]
        cy, cx = reg.centroid
        area = reg.area
        mj, mn = reg.axis_major_length, reg.axis_minor_length
        dets.append((cx + x0, cy + y0, area, mj, mn, z[y, x]))
    D = np.array(dets)
    # match to truth (any particle)
    rows = []
    for (x, y, area, mj, mn, zz) in dets:
        dd = np.hypot(Pq[:, 0] - x, Pq[:, 1] - y) * pix
        j = int(np.argmin(dd)); p = parts[j]
        near = dd[j] <= 0.5 * p["eqd"] + 5
        rows.append((near, j, area, mj, mn, zz, math.sqrt(4 * area / math.pi) * pix, mj / max(mn, 1e-6)))
    near = np.array([rw[0] for rw in rows])
    print("se %.2f zk %d frac %.2f: ndet %d near-truth %d  (wanted in tile %d)" % (se, zk, frac, len(rows), near.sum(), len(want)))
    # size relation for near detections of true kind a/d/L
    X = np.array([[parts[rw[1]]["eqd"], rw[6], rw[7], parts[rw[1]]["asp"]] for rw in rows if rw[0]])
    for t_lo, t_hi in ((10, 25), (25, 40), (40, 60), (60, 90), (90, 130)):
        s = X[(X[:, 0] >= t_lo) & (X[:, 0] < t_hi)]
        if len(s):
            print("   true eqd %3d-%3d n %3d  measured d_area/true pct10/50/90 %s" % (t_lo, t_hi, len(s), np.percentile(s[:, 1] / s[:, 0], [10, 50, 90]).round(2)))
    # F1 using area-diameter measured with a correction = subtract halo
    for corr in (0.0, 4.0, 8.0):
        ret = []
        for rw, dt in zip(rows, dets):
            dm = math.sqrt(max(rw[6] ** 2 - 0, 0)) - corr
            eq = CUBE = 1.2407 * math.sqrt(rw[2]) * pix - corr
            if lo * 0.9 <= eq <= hi * 1.1 and rw[7] <= 1.6 * 1.3:
                ret.append(dt)
        used = set(); tp = 0
        for x, y, *_ in ret:
            dd = np.hypot(Pq[:, 0] - x, Pq[:, 1] - y) * pix
            for j in np.argsort(dd)[:3]:
                if j in used or j not in want:
                    continue
                if dd[j] <= 0.5 * parts[j]["eqd"] + 5:
                    used.add(j); tp += 1; break
        prec = tp / max(len(ret), 1); rec = tp / len(want)
        print("   corr %.0f: returned %d matched %d prec %.2f rec %.2f f1 %.2f" % (corr, len(ret), tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
