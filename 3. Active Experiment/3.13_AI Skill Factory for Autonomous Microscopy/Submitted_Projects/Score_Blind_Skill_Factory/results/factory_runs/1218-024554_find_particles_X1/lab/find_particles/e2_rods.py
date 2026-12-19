"""offline: dark-body rod detector on stored single tiles (e1 pkl), compared with truth (development only)."""
import pickle, sys, math
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"


def measure(mask, s, pxn):
    rr, cc = np.nonzero(mask)
    r0, c0 = rr.mean(), cc.mean()
    cov = np.cov(np.vstack([rr - r0, cc - c0]))
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    # bar of length L and width W has variance L^2/12 and W^2/12 along its axes
    L = math.sqrt(12 * max(ev[0], 1e-6)) * pxn
    W = math.sqrt(12 * max(ev[1], 1e-6)) * pxn
    return r0, c0, L, W, len(rr)


def detect(d, pxn, k=4.0, smooth=1.0, half=0.5, min_area=8):
    bg = ndi.gaussian_filter(d, 40)
    x = d / np.maximum(bg, 1e-9) - 1.0
    s = ndi.gaussian_filter(x, smooth)
    r = s - ndi.gaussian_filter(s, 15)
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    seed = r < -k * sig
    seed = ndi.binary_opening(seed, iterations=0) if False else seed
    lab, nl = ndi.label(ndi.binary_closing(seed, iterations=1))
    out = []
    sl = ndi.find_objects(lab)
    for i, ss in enumerate(sl, start=1):
        if ss is None:
            continue
        r0s = slice(max(ss[0].start - 6, 0), ss[0].stop + 6); c0s = slice(max(ss[1].start - 6, 0), ss[1].stop + 6)
        sub = lab[r0s, c0s] == i
        if sub.sum() < min_area:
            continue
        rs = r[r0s, c0s]
        v = np.percentile(rs[sub], 20)  # robust deepest value
        m2 = (rs < half * v)
        l2, _ = ndi.label(m2)
        ids = np.unique(l2[sub]); ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        m3 = np.isin(l2, ids)
        if m3.sum() < min_area:
            continue
        r_, c_, L, W, a = measure(m3, rs, pxn)
        out.append((r_ + r0s.start, c_ + c0s.start, L, W, a, v / sig))
    return out


if __name__ == "__main__":
    seed = int(sys.argv[1]); df = float(sys.argv[2])
    k = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
    half = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    D = pickle.load(open(LAB + "e1_%d.pkl" % seed, "rb"))
    cx, cy = D["centre"]; ox, oy = D["off"]
    X0, Y0 = cx + ox, cy + oy
    px = D["px"] * 1e9
    n = 1024; c = (n - 1) / 2
    A = np.array([[0.99410, 0.10848], [-0.10848, 0.99410]]) * px
    img = D["imgs"][df]
    dets = detect(img, px, k=k, half=half)
    lo, hi = D["params"]["size_nm"]; a0, a1 = D["params"]["aspect"]
    # truth inside tile (margin 20px)
    T = []
    for p in D["ps"]:
        pr, pc = np.linalg.solve(A, np.array([p["x_nm"] - X0, p["y_nm"] - Y0]))
        pr += c; pc += c
        if 20 < pr < n - 20 and 20 < pc < n - 20:
            s = p["size_nm"]
            T.append((pr, pc, p["equivalent_diameter_nm"], s["L"] / s["d"] if "L" in s else 1.0, s.get("d"), s.get("L"), p["shape"]))
    rods = [t for t in T if t[6] == "rod"]
    print("tile truth", len(T), "rods", len(rods), "dets", len(dets))
    # pair each rod with nearest detection (<= 8 px): compare L, W
    errs = []
    for t in rods:
        best = None
        for q in dets:
            dd = math.hypot(q[0] - t[0], q[1] - t[1])
            if dd < 10 and (best is None or dd < best[0]):
                best = (dd, q)
        if best:
            q = best[1]
            errs.append((t[4], t[5], q[3], q[2], best[0]))
    errs = np.array(errs)
    print("rods paired", len(errs), "of", len(rods))
    if len(errs):
        print("W_meas/d true: median %.2f  (meas - true) median %.1f nm" % (np.median(errs[:, 2] / errs[:, 0]), np.median(errs[:, 2] - errs[:, 0])))
        print("L_meas/L true: median %.2f  (meas - true) median %.1f nm" % (np.median(errs[:, 3] / errs[:, 1]), np.median(errs[:, 3] - errs[:, 1])))
    # query F1 on the tile
    want = [t for t in T if lo <= t[2] <= hi and a0 <= t[3] <= a1]
    sel = []
    for q in dets:
        L, W = q[2], q[3]
        asp = L / max(W, 1e-6)
        if asp >= 2.0:
            dr, lr = W, L
            eqd = (1.5 * dr * dr * lr) ** (1 / 3)
            if lo * 0.9 <= eqd <= hi * 1.1 and asp >= a0 * 0.8:
                sel.append(q)
    used = set(); tp = 0
    for q in sel:
        for i, t in enumerate(want):
            if i not in used and math.hypot(t[0] - q[0], t[1] - q[1]) * px <= 0.5 * t[2] + 5:
                used.add(i); tp += 1; break
    P = tp / len(sel) if sel else 0; R = tp / len(want) if want else 1
    print("want", len(want), "sel", len(sel), "tp", tp, "P %.2f R %.2f F1 %.2f" % (P, R, 2 * P * R / (P + R + 1e-9)))
