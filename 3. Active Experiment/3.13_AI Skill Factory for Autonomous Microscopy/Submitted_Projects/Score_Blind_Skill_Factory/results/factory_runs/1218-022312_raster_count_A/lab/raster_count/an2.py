import numpy as np
from scipy import ndimage as ndi
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
for seed in (453, 255, 140):
    d = np.load(OUT + "e3_%d_img.npy" % seed).astype(float)
    pts = np.load(OUT + "e3_%d_truth.npy" % seed)
    ins = (pts[:, 0] > 100) & (pts[:, 0] < 924) & (pts[:, 1] > 100) & (pts[:, 1] < 924)
    pts = pts[ins]
    print(seed, "true in central", len(pts), "diam<7:", (pts[:, 2] < 7).sum(), ">10:", (pts[:, 2] > 10).sum())
    for s1 in (0.8, 1.2):
        b = ndi.gaussian_filter(d, s1) - ndi.gaussian_filter(d, 6)
        mad = 1.4826 * np.median(np.abs(b - np.median(b)))
        b = b[100:-100, 100:-100]
        z = -b / mad
        for k in (3, 4, 5):
            # local minima of z above k
            mx = ndi.maximum_filter(z, size=5)
            pk = np.argwhere((z == mx) & (z > k))
            # match
            P = pk[:, ::-1] + 100.0
            hit = 0
            miss_d = []
            for (x, y, dd) in pts:
                dist = np.hypot(P[:, 0] - x, P[:, 1] - y)
                if len(dist) and dist.min() < 3:
                    hit += 1
                else:
                    miss_d.append(dd)
            fp = 0
            for (x, y) in P:
                if np.hypot(pts[:, 0] - x, pts[:, 1] - y).min() >= 3:
                    fp += 1
            print("  s1", s1, "k", k, "peaks", len(P), "recall %.2f" % (hit / len(pts)), "fp", fp, "missed med diam %.1f" % (np.median(miss_d) if miss_d else 0))
