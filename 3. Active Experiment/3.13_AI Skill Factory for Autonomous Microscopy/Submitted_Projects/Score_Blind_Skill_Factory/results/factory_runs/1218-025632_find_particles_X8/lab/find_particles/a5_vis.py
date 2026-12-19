import sys
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
for seed in (99, 209):
    a = np.load(LAB + "t5run_%d.npy" % seed).astype(float)
    T = np.load(LAB + "t5truth_%d.npy" % seed)
    n = a.shape[0]
    bg = ndi.gaussian_filter(a, 40)
    r = a / bg - 1
    z = ndi.gaussian_filter(r, 1.5)
    m_ = 1.4826 * np.median(np.abs(z - np.median(z)))
    zz = z / m_
    # all particles in frame
    sel = (T[:, 0] > 20) & (T[:, 0] < n - 20) & (T[:, 1] > 20) & (T[:, 1] < n - 20)
    T = T[sel]
    zmin = np.array([zz[int(round(t[0])) - 2:int(round(t[0])) + 3, int(round(t[1])) - 2:int(round(t[1])) + 3].min() for t in T])
    print("== seed", seed, "n particles in frame", len(T), " (all classes)")
    isrod = T[:, 5] > 0
    for name, mask in (("rods", isrod), ("round", ~isrod)):
        print(name, "n", mask.sum())
        for lo, hi in ((0, 10), (10, 15), (15, 20), (20, 30), (30, 40), (40, 60), (60, 120), (120, 1000)):
            s = mask & (T[:, 2] >= lo) & (T[:, 2] < hi)
            if s.sum() == 0:
                continue
            v = zmin[s]
            print("  d_eq %3d-%3d: n %4d  visible(z<-5): %3.0f%%  (z<-15): %3.0f%%  median %.1f" % (
                lo, hi, s.sum(), 100 * np.mean(v < -5), 100 * np.mean(v < -15), np.median(v)))
    if isrod.any():
        for lo, hi in ((0, 6), (6, 9), (9, 12), (12, 16), (16, 30)):
            s = isrod & (T[:, 6] >= lo) & (T[:, 6] < hi)
            if s.sum():
                print("  rod width %2d-%2d nm: n %3d visible(z<-5) %3.0f%%  median %.1f; L pct %s" % (
                    lo, hi, s.sum(), 100 * np.mean(zmin[s] < -5), np.median(zmin[s]), np.round(np.percentile(T[s, 5], [10, 50, 90]))))
        print("  aspect of rods pct", np.round(np.percentile(T[isrod, 3], [0, 10, 50, 90, 100]), 2))
    # does visibility relate to position (e.g. holes / thickness)?
    # frac of visible by quadrant
    vis = zmin < -5
    print("  overall visible fraction %.2f" % vis.mean())
