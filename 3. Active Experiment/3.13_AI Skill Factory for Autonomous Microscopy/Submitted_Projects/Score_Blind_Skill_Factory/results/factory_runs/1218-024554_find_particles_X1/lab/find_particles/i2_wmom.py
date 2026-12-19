"""i2: intensity-weighted second moments of dark bars (cylinder thickness profile: sqrt(12 var) = 0.866 d)."""
import sys, math
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles")
from i1_rods import load, n


def wbars(x, pxn, k=4.0, depth=0.15, minpx=8, smooth=1.0, grow=2, thr=0.0):
    s = ndi.gaussian_filter(x, smooth)
    r = s - ndi.gaussian_filter(s, 15)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    lab, nl = ndi.label(ndi.binary_closing(r < -k * sig, iterations=1))
    out = []
    for i, ss in enumerate(ndi.find_objects(lab), start=1):
        ra, rb = max(ss[0].start - 8, 0), min(ss[0].stop + 8, n)
        ca, cb = max(ss[1].start - 8, 0), min(ss[1].stop + 8, n)
        sub = lab[ra:rb, ca:cb] == i
        if sub.sum() < minpx:
            continue
        rs = r[ra:rb, ca:cb]
        v = float(np.percentile(rs[sub], 20))
        l2, _ = ndi.label(rs < depth * v)
        ids = np.unique(l2[sub]); ids = ids[ids > 0]
        if ids.size == 0:
            continue
        m3 = np.isin(l2, ids)
        if m3.sum() < minpx:
            continue
        rr0, cc0 = np.nonzero(m3)
        if rr0.min() + ra <= 1 or cc0.min() + ca <= 1 or rr0.max() + ra >= n - 2 or cc0.max() + ca >= n - 2:
            continue
        reg = ndi.binary_dilation(m3, iterations=grow) if grow else m3
        w = np.where(reg, np.maximum(-rs - thr * sig, 0.0), 0.0)
        rr, cc = np.nonzero(w > 0)
        ww = w[rr, cc]
        r0 = (ww * rr).sum() / ww.sum(); c0 = (ww * cc).sum() / ww.sum()
        cov = np.array([[(ww * (rr - r0) ** 2).sum(), (ww * (rr - r0) * (cc - c0)).sum()],
                        [(ww * (rr - r0) * (cc - c0)).sum(), (ww * (cc - c0) ** 2).sum()]]) / ww.sum()
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        out.append((r0 + ra, c0 + ca, ev[0], ev[1], v / sig, m3.sum()))
    return out


if __name__ == "__main__":
    for seed in [int(a) for a in sys.argv[1:]]:
        D, T, pxn = load(seed)
        x = D["preps"][0].astype(float)
        P = np.array([p["pix"] for p in T])
        for (smooth, grow, thr) in ((1.0, 2, 0.0), (1.0, 3, 0.0), (1.0, 3, 1.0), (0.7, 3, 0.0)):
            B = wbars(x, pxn, smooth=smooth, grow=grow, thr=thr)
            Wr, Lr, Wb, Lb = [], [], [], []
            for (r0, c0, e1, e2, dep, npx) in B:
                dist = np.hypot(P[:, 0] - r0, P[:, 1] - c0) * pxn
                j = int(np.argmin(dist)); p = T[j]
                if dist[j] > 20 or p["shape"] != "rod":
                    continue
                # remove the smoothing variance (Gaussian sigma = smooth px) from both
                v1 = max(e1 - smooth ** 2, 0.3); v2 = max(e2 - smooth ** 2, 0.3)
                Wr.append(math.sqrt(12 * v2) * pxn / p["size"]["d"]); Lr.append(math.sqrt(12 * v1) * pxn / p["size"]["L"])
                Wb.append(math.sqrt(12 * e2) * pxn / p["size"]["d"]); Lb.append(math.sqrt(12 * e1) * pxn / p["size"]["L"])
            f = lambda a: "%.3f (%.3f-%.3f)" % (np.median(a), *np.percentile(a, [25, 75]))
            print("seed %d smooth %.1f grow %d thr %.1f: n=%d  Wm/d (var corr) %s | no corr %s | L/Ltrue corr %s | no corr %s" % (
                seed, smooth, grow, thr, len(Wr), f(Wr), f(Wb), f(Lr), f(Lb)))
