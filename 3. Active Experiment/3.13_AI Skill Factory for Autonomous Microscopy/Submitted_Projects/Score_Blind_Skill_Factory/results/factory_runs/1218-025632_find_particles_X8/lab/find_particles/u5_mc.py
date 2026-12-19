import importlib.util, sys, warnings
import numpy as np
from scipy import ndimage as ndi
warnings.simplefilter("ignore")
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("s10", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._KEEP_FEAT = True
mod.threshold_otsu = lambda x: 1 / 0
from skimage.filters import threshold_otsu
px = 1.745
rng = np.random.default_rng(1)


def disc(r, y, x, rd):
    n = r.shape[0]
    R = int(np.ceil(2 * rd)) + 1
    y0, y1, x0, x1 = int(round(y)) - R, int(round(y)) + R + 1, int(round(x)) - R, int(round(x)) + R + 1
    if y0 < 0 or x0 < 0 or y1 > n or x1 > n:
        return np.nan
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - y, xx - x)
    sub = r[y0:y1, x0:x1]
    return sub[rr <= 0.7 * rd].mean() - sub[(rr >= 1.3 * rd) & (rr <= 2.0 * rd)].mean()


for seed in (209, 193):
    if seed == 209:
        a = np.load(LAB + "t5run_209.npy").astype(float)
        T = np.load(LAB + "t5truth_209.npy")
    else:
        a = np.load(LAB + "t4run_193.npy").astype(float)
        T = np.load(LAB + "t4truth_193.npy")
    n = a.shape[0]
    r = a / ndi.gaussian_filter(a, 60) - 1.0
    objs, nall, mad, inf = mod._detect(a, px, 20.0, 60.0, False, 1.76)
    F = np.array(inf["_feat"])
    c0 = (n - 1) / 2.0
    half = 3000.0 / px
    W = T[T[:, 4] > 0]
    Wn = int(((np.abs(W[:, 0] - c0) <= half) & (np.abs(W[:, 1] - c0) <= half)).sum())
    reg = (np.abs(F[:, 0] - c0) <= half) & (np.abs(F[:, 1] - c0) <= half)
    cls = np.zeros(len(F), int)
    for k, f in enumerate(F):
        dd = np.hypot(T[:, 0] - f[0], T[:, 1] - f[1]) * px - (0.5 * T[:, 2] + 5)
        j = np.argmin(dd)
        if dd[j] <= 0:
            cls[k] = 2 if T[j, 4] > 0 else 1
    rad = 0.5 * F[:, 2] / px
    mc = np.array([disc(r, f[0], f[1], rd) for f, rd in zip(F, rad)])
    # null spread of the disc contrast by radius (robust sd of random positions)
    nr = 3000
    ry, rx = rng.uniform(100, n - 100, nr), rng.uniform(100, n - 100, nr)
    rn = rng.choice(rad, nr)
    cn = np.array([disc(r, y, x, rd) for y, x, rd in zip(ry, rx, rn)])
    # robust sd as a function of radius (3 bins)
    edges = np.percentile(rad, [0, 33, 66, 100])
    sd = np.zeros(len(F))
    for i in range(3):
        sel_n = (rn >= edges[i]) & (rn <= edges[i + 1])
        sdv = 1.4826 * np.nanmedian(np.abs(cn[sel_n] - np.nanmedian(cn[sel_n])))
        sd[(rad >= edges[i]) & (rad <= edges[i + 1])] = sdv
    z = -mc / sd
    ld = np.log10(np.maximum(F[:, 4], 1e-3))
    cut = 10 ** float(threshold_otsu(ld))
    deep = F[:, 4] >= cut
    rho_med = np.median(F[deep, 5])
    asp_cut = min(1.76, max(1.1, np.percentile(F[deep, 3], 75) + 0.05))
    base = (F[:, 5] >= 0.86 * rho_med) & (F[:, 3] <= asp_cut)
    print("seed", seed, "cut %.1f rho_med %.3f asp_cut %.3f" % (cut, rho_med, asp_cut))
    for c_, cn_ in ((0, "none"), (1, "other"), (2, "WANTED")):
        s = reg & (cls == c_) & base & (F[:, 4] < cut) & (F[:, 4] >= 0.2 * cut)
        print("  shallow zone (0.2cut<=dep<cut) %-7s n %4d  z pct(10,25,50,75,90) %s" % (cn_, s.sum(), np.round(np.nanpercentile(z[s], [10, 25, 50, 75, 90]), 1) if s.sum() else None))

    def f1(sel):
        s = reg & sel
        tp = int((s & (cls == 2)).sum())
        nf = int(s.sum())
        pr, rc = tp / max(nf, 1), tp / Wn
        return nf, tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)
    print("  baseline v5 (low .5cut):", "n %d tp %d prec %.2f rec %.2f f1 %.3f" % f1(base & (F[:, 4] >= 0.5 * cut)))
    for lowf in (0.0, 0.1, 0.2, 0.3):
        for zt in (3, 5, 8, 12, 20):
            sel = base & (((F[:, 4] >= 0.5 * cut)) | ((F[:, 4] >= lowf * cut) & (z >= zt)))
            print("  lowf %.1f z>=%2d:" % (lowf, zt), "n %d tp %d prec %.2f rec %.2f f1 %.3f" % f1(sel))
    for zt in (5, 8, 12, 20, 30):
        sel = base & (z >= zt)
        print("  z only (no depth) z>=%2d:" % zt, "n %d tp %d prec %.2f rec %.2f f1 %.3f" % f1(sel))
