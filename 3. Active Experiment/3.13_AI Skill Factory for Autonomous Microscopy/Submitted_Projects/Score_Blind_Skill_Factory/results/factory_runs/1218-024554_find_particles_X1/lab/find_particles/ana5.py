import pickle
import sys
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
recs = []
for seed in [int(s) for s in sys.argv[1:]]:
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]
    x0, y0 = r["x0y0"]
    M = np.array(r["out"]["image_to_stage"]); pxn = r["out"]["pixel_nm"]
    tile0 = [t for t in r["tiles"] if t[0] == (0, 0)][0][1].astype(float)
    n = tile0.shape[0]
    Minv = np.linalg.inv(M)
    # truth in tile pixels
    T = []
    for p in r["particles"]:
        v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
        pr, pc = (v @ Minv) / pxn + (n - 1) / 2.0
        a = p["size_nm"]
        asp = a["L"] / a["d"] if "L" in a else 1.0
        T.append((pr, pc, float(p["equivalent_diameter_nm"]), asp, p["material"]))
    s = ndi.gaussian_filter(tile0, 1.0)
    rr_ = s - ndi.gaussian_filter(s, 12)
    sig = 1.4826 * np.median(np.abs(rr_ - np.median(rr_)))
    dev = ndi.gaussian_filter(np.abs(rr_), 1.0)
    edge = dev > 3 * sig
    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=4)), iterations=1)
    fl, nf = ndi.label(fine)
    R, C = np.mgrid[0:n, 0:n]
    blobs = []
    for k, sl in enumerate(ndi.find_objects(fl), start=1):
        mask = fl == k
        area = mask.sum()
        if area < 6:
            continue
        rr, cc = np.nonzero(mask)
        r0, c0 = rr.mean(), cc.mean()
        if r0 < 14 or c0 < 14 or r0 > n - 15 or c0 > n - 15:
            continue
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([rr - r0, cc - c0]))))[::-1]
        asp = np.sqrt(ev[0] / max(ev[1], 1e-6))
        dA = np.sqrt(4 * area / np.pi) * pxn
        md = ndi.binary_dilation(mask, iterations=3)
        w = np.clip(dev - 1.5 * sig, 0, None) * md
        W = w.sum()
        ring = np.sqrt(3.0 * (w * ((R - (w * R).sum() / W) ** 2 + (C - (w * C).sum() / W) ** 2)).sum() / W) * pxn
        blobs.append((r0, c0, dA, ring, asp, area))
    blobs = np.array(blobs)
    recs.append((T, blobs, pxn, seed))


def evalF1(T, blobs, pxn, est, lo, hi, amax):
    wanted = [i for i, t in enumerate(T) if 40 <= t[2] <= 120 and 1.0 <= t[3] <= 1.6 and 14 < t[0] < 1010 and 14 < t[1] < 1010]
    used = set(); tp = 0; nf = 0
    for b, e in zip(blobs, est):
        if not (lo <= e <= hi) or b[4] > amax:
            continue
        nf += 1
        for i in wanted:
            t = T[i]
            if i in used:
                continue
            if np.hypot(t[0] - b[0], t[1] - b[1]) * pxn <= 0.5 * t[2] + 5:
                used.add(i); tp += 1
                break
    prec = tp / max(nf, 1); rec = tp / max(len(wanted), 1)
    return nf, tp, len(wanted), prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0)


for T, blobs, pxn, seed in recs:
    print('seed', seed, 'blobs', len(blobs))
    for name, f in [('dA-e', lambda b: b[:, 2] - 8.9), ('1.2407*ring', lambda b: 1.2407 * b[:, 3]), ('avg(dA-e, 1.24 ring)', lambda b: 0.5 * (b[:, 2] - 8.9 + 1.2407 * b[:, 3])), ('min(dA-e, 1.24ring)', lambda b: np.minimum(b[:, 2] - 8.9, 1.2407 * b[:, 3]))]:
        est = f(blobs)
        for lo in [36, 38, 40, 42, 44]:
            v = evalF1(T, blobs, pxn, est, lo, 120, 1.6)
            print('  %-22s lo %d: nf %d tp %d nw %d P %.2f R %.2f F1 %.2f' % ((name, lo) + v))
