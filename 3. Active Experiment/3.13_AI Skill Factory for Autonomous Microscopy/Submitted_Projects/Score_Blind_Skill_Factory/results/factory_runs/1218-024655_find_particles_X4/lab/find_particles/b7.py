import pickle, math, sys
import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
PX = 2.93603


def asp(s):
    return s["L"] / s["d"] if "L" in s else 1.0


def bandpow(x, sm):
    b = ndi.gaussian_filter(x, 2.0) - ndi.gaussian_filter(x, 6.0)
    sb = 1.4826 * np.median(np.abs(b - np.median(b)))
    return ndi.gaussian_filter(np.clip(b * b, 0, 16 * sb * sb), sm)


res = {}
for seed in (432, 86):
    o = pickle.load(open(LAB + "b5_%d.pkl" % seed, "rb"))
    tiles = {k: x.astype(np.float64) for k, x in o["tiles"].items()}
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
    print(seed, "returned", len(ret), "TP", lab.sum(), "true", len(ps), "base F1 %.3f" % (2 * lab.sum() / (len(ret) + len(ps))))
    for sm in (12, 20):
        B = {k: bandpow(x, sm) for k, x in tiles.items()}
        allB = np.concatenate([b.ravel() for b in B.values()])
        film = np.percentile(allB, 75)
        print("  sm", sm, "film level (p75) %.3g; frac of pixels below 0.8/0.7/0.6 film: %.3f %.3f %.3f" % (
            film, (allB < 0.8 * film).mean(), (allB < 0.7 * film).mean(), (allB < 0.6 * film).mean()))
        for thr in (0.6, 0.7, 0.8):
            dist = {k: ndi.distance_transform_edt(~(b < thr * film)) * PX for k, b in B.items()}
            for margin in (30.0, 60.0, 100.0):
                dd = np.array([dist[int(d[10])][int(min(max(d[11], 0), 1023)), int(min(max(d[12], 0), 1023))] for d in ret])
                keep = dd >= margin
                tpn = int((lab & keep).sum()); n = int(keep.sum())
                print("    thr %.1f margin %5.0f nm: found %3d matched %3d (rejected %2d, of which TP %2d)  F1 %.3f" % (
                    thr, margin, n, tpn, int((~keep).sum()), int((lab & ~keep).sum()), 2 * tpn / (n + len(ps))))
