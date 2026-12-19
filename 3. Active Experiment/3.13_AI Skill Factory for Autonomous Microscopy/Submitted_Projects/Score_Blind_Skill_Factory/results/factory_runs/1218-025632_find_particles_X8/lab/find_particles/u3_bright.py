import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
px = 1.745
rng = np.random.default_rng(0)
for seed, fa, ft in ((209, "t5run_209.npy", "t5truth_209.npy"), (193, "t4run_193.npy", "t4truth_193.npy")):
    a = np.load(LAB + fa).astype(float)
    T = np.load(LAB + ft)
    n = a.shape[0]
    bg = ndi.gaussian_filter(a, 60)
    r = a / bg - 1.0
    allp = T[:, :2]
    W = T[T[:, 4] > 0]
    c0 = (n - 1) / 2.0
    half = 3000.0 / px
    W = W[(np.abs(W[:, 0] - c0) < half) & (np.abs(W[:, 1] - c0) < half)]
    # integral images for fast disc means
    def disc_contrast(rc, cc, rad):
        out = []
        for (y, x, rd) in zip(rc, cc, rad):
            R = int(np.ceil(2 * rd)) + 1
            y0, y1, x0, x1 = int(y) - R, int(y) + R + 1, int(x) - R, int(x) + R + 1
            if y0 < 0 or x0 < 0 or y1 > n or x1 > n:
                out.append(np.nan)
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            rr = np.hypot(yy - y, xx - x)
            sub = r[y0:y1, x0:x1]
            inn = sub[rr <= 0.7 * rd].mean()
            ann = sub[(rr >= 1.3 * rd) & (rr <= 2.0 * rd)].mean()
            out.append(inn - ann)
        return np.array(out)
    rad_w = 0.5 * W[:, 2] / px * 0.9
    cw = disc_contrast(W[:, 0], W[:, 1], rad_w)
    # null: random positions at least 3 diameters from any true particle (any class), same radii
    nr = 4000
    rr_ = rng.uniform(100, n - 100, nr)
    cc_ = rng.uniform(100, n - 100, nr)
    rad_n = rng.choice(rad_w, nr)
    near = np.zeros(nr, bool)
    for i in range(0, nr, 500):
        d = np.hypot(rr_[i:i + 500, None] - allp[None, :, 0], cc_[i:i + 500, None] - allp[None, :, 1])
        near[i:i + 500] = (d < 3 * 0.5 * np.maximum(T[None, :, 2], 40) / px).any(axis=1)
    keep = ~near
    cn = disc_contrast(rr_[keep], cc_[keep], rad_n[keep])
    # dark-side depth for the wanted (same measure)
    print("seed", seed, "wanted", len(W), "null", keep.sum())
    for lo, hi in ((20, 30), (30, 45), (45, 60)):
        s = (W[:, 2] >= lo) & (W[:, 2] < hi)
        s2 = np.isin(np.arange(len(rad_n)), np.where(keep)[0])
        # null with the same radius bin
        radbin = (rad_n[keep] * 2 * px / 0.9 >= lo) & (rad_n[keep] * 2 * px / 0.9 < hi)
        cw_b = cw[s]
        cn_b = cn[radbin]
        cw_b = cw_b[~np.isnan(cw_b)]
        cn_b = cn_b[~np.isnan(cn_b)]
        print("  d %d-%d: wanted n %d  contrast pct(10,25,50,75,90) %s" % (lo, hi, len(cw_b), np.round(100 * np.percentile(cw_b, [10, 25, 50, 75, 90]), 2)))
        print("            null   n %d  contrast pct(10,25,50,75,90) %s  | null sd %.3f %%" % (len(cn_b), np.round(100 * np.percentile(cn_b, [10, 25, 50, 75, 90]), 2), 100 * np.std(cn_b)))
        thr_dark = np.percentile(cn_b, 1)
        thr_bright = np.percentile(cn_b, 99)
        print("            wanted frac below null 1%% (dark): %.2f   above null 99%% (bright): %.2f   (null 99%%=%.2f%%, 1%%=%.2f%%)" % (
            (cw_b < thr_dark).mean(), (cw_b > thr_bright).mean(), 100 * thr_bright, 100 * thr_dark))
