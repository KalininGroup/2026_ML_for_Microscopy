import json, math, sys
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
P = np.load(LAB + "A_s51_particles.npy")
meta = json.load(open(LAB + "A_s51_meta.json"))
A = np.array([[0.1085, 0.9941], [0.9941, -0.1085]])
cx0, cy0 = meta["truth"]["centre_nm"]
ox, oy = meta["truth"]["offset_nm"]
true_c20 = (cx0 + ox, cy0 + oy)

sets = {}
d = np.load(LAB + "A_s51_m8300_2048.npy")
last = json.load(open(LAB + "A_s51_m8300_last.json"))
sets["8300x 2048px 0.5s"] = (d, last["px_nm"], last["centre_nm"])
d = np.load(LAB + "A_s51_m7300_2048.npy")
last = json.load(open(LAB + "A_s51_m7300_last.json"))
sets["7300x 2048px 0.5s"] = (d, last["px_nm"], last["centre_nm"])
d = np.load(LAB + "tile_s51_1024_c.npy")
sets["20kx 1024px 0.5s"] = (d, 2.936, true_c20)
rng = np.random.default_rng(0)
for name, (d, px, c) in sets.items():
    n = d.shape[0]
    print("==", name, "mean", d.mean(), "px", px, "counts/nm2", d.mean() / px ** 2, "rel noise/px", d.std() / d.mean())
    off = (A @ (P[:, :2] - np.array(c)).T).T
    col = off[:, 0] / px + (n - 1) / 2
    row = off[:, 1] / px + (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    res = {}
    # integral-image approach: disc mean via uniform filter of radius ~ r
    hp = d / ndi.gaussian_filter(d, 40.0 / px * 4) - 1.0
    sig = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    for lo, hi in ((10, 30), (20, 60), (40, 120)):
        sel = (P[:, 2] >= lo) & (P[:, 2] <= hi) & (P[:, 3] <= 1.6)
        zs = []
        for k in np.where(sel)[0]:
            r = P[k, 2] / 2 / px
            if r < 0.7:
                r = 0.7
            c_, r_ = col[k], row[k]
            m = int(4 * r) + 4
            if c_ < m or r_ < m or c_ > n - m - 1 or r_ > n - m - 1:
                continue
            x0, y0 = int(round(c_)), int(round(r_))
            sub = hp[y0 - m:y0 + m + 1, x0 - m:x0 + m + 1]
            gy, gx = np.mgrid[-m:m + 1, -m:m + 1]
            rr = np.hypot(gx - (c_ - x0), gy - (r_ - y0))
            disc = rr <= r
            ann = (rr > 1.8 * r) & (rr < 3.5 * r)
            if disc.sum() < 3 or ann.sum() < 5:
                continue
            contrast = sub[disc].mean() - sub[ann].mean()
            z = contrast / (sig / math.sqrt(disc.sum()))
            zs.append(z)
        zs = np.array(zs)
        if len(zs):
            print("  size %d-%d: n=%d  z median %.1f  frac z<-3: %.2f  frac z<-4: %.2f   p25 %.1f p75 %.1f" % (lo, hi, len(zs), np.median(zs), np.mean(zs < -3), np.mean(zs < -4), np.percentile(zs, 25), np.percentile(zs, 75)))
