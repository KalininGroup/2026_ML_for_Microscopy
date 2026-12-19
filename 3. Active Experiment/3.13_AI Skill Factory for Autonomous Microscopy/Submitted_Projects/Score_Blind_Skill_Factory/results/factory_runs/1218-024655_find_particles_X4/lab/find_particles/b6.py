import pickle, math, sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
PX = 2.93603


def asp(s):
    return s["L"] / s["d"] if "L" in s else 1.0


def feats(x):
    s = ndi.gaussian_filter(x, 1.0)
    r = s - ndi.gaussian_filter(s, 12)
    # A: lag-3 covariance, robustly clipped, smoothed over ~ 10 px
    lag = 3
    c = np.zeros_like(r)
    c[:, :-lag] += r[:, :-lag] * r[:, lag:]
    c[:-lag, :] += r[:-lag, :] * r[lag:, :]
    sig = 1.4826 * np.median(np.abs(r - np.median(r)))
    lim = 6 * sig * sig
    A = ndi.gaussian_filter(np.clip(c, -lim, lim), 10)
    # B: power of the band 1.5-6 px (sigma 2 minus sigma 6), clipped
    b = ndi.gaussian_filter(x, 2.0) - ndi.gaussian_filter(x, 6.0)
    sb = 1.4826 * np.median(np.abs(b - np.median(b)))
    B = ndi.gaussian_filter(np.clip(b * b, 0, 16 * sb * sb), 10)
    return A, B


for seed in (432, 86):
    o = pickle.load(open(LAB + "b5_%d.pkl" % seed, "rb"))
    tiles = o["tiles"]
    F = {k: feats(x.astype(np.float64)) for k, x in tiles.items()}
    refA = np.median(np.concatenate([f[0].ravel() for f in F.values()]))
    refB = np.median(np.concatenate([f[1].ravel() for f in F.values()]))
    allA = np.concatenate([f[0].ravel() for f in F.values()]) / refA
    allB = np.concatenate([f[1].ravel() for f in F.values()]) / refB
    print(seed, "A/ref pct 1,5,10,25,50,75,90:", np.percentile(allA, [1, 5, 10, 25, 50, 75, 90]).round(2))
    print(seed, "B/ref pct 1,5,10,25,50,75,90:", np.percentile(allB, [1, 5, 10, 25, 50, 75, 90]).round(2))
    if seed == 432:
        # picture of tile with smallest B percentile
        k = min(F, key=lambda kk: np.percentile(F[kk][1], 10))
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        axs[0].imshow(tiles[k], cmap="gray", vmin=-0.02, vmax=0.02); axs[0].set_title("tile %d" % k)
        axs[1].imshow(F[k][0] / refA, vmin=0, vmax=2); axs[1].set_title("A lag3 cov / ref")
        axs[2].imshow(F[k][1] / refB, vmin=0, vmax=2); axs[2].set_title("B band power / ref")
        plt.tight_layout(); plt.savefig(LAB + "b6_%d.png" % seed, dpi=45)
    lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
    ps = [t for t in o["truth"] if lo <= t[2] <= hi and alo <= asp(t[3]) <= ahi]
    ret = [d for d in o["det"] if lo <= d[2] <= hi and alo <= d[3] <= ahi and d[6] <= 600]
    used = set(); lab = []
    for d in ret:
        hit = None
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p[0] - d[0], p[1] - d[1]) <= 0.5 * p[2] + 5:
                hit = i; break
        if hit is not None:
            used.add(hit)
        lab.append(hit is not None)
    lab = np.array(lab)
    print(seed, "returned", len(ret), "TP", lab.sum(), "true", len(ps))
    for name, idx, ref in (("A", 0, refA), ("B", 1, refB)):
        for margin in (40.0,):
            vals = []
            for d in ret:
                k, r, c = int(d[10]), d[11], d[12]
                reach = (0.5 * d[6] + margin) / PX
                m = F[k][idx] / ref
                i0, i1 = int(max(0, r - reach)), int(min(m.shape[0], r + reach + 1))
                j0, j1 = int(max(0, c - reach)), int(min(m.shape[1], c + reach + 1))
                yy, xx = np.mgrid[i0:i1, j0:j1]
                sel = (yy - r) ** 2 + (xx - c) ** 2 <= reach * reach
                vals.append(m[i0:i1, j0:j1][sel].min() if sel.any() else 1.0)
            vals = np.array(vals)
            print("  feature", name, "margin", margin, "TP pct 5/25/50:", np.percentile(vals[lab], [5, 25, 50]).round(2),
                  "FP pct 25/50/75/95:", np.percentile(vals[~lab], [25, 50, 75, 95]).round(2))
            for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                keep = vals >= thr
                tpn = int((lab & keep).sum()); n = int(keep.sum())
                print("     thr %.1f found %3d matched %3d F1 %.3f" % (thr, n, tpn, 2 * tpn / (n + len(ps))))
