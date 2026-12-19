import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e10_d.npy"); T = np.load(LAB + "e10_T.npy"); c = np.load(LAB + "e10_c.npy")
px = 3.4904
th = np.radians(-6)
A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
q = ((T[:, :2] - c)[:, ::-1] / px) @ A.T + 1024
dd = d / np.median(d)
dd = dd / ndi.gaussian_filter(dd, 40)
for sig in (1.0, 1.5, 2.5):
    s = ndi.gaussian_filter(dd, sig)
    noise = 1.4826 * np.median(np.abs(s - np.median(s)))
    mn = ndi.minimum_filter(s, size=5)
    sel = (T[:, 2] >= 20) & (T[:, 2] <= 60) & (q[:, 0] > 8) & (q[:, 0] < 2040) & (q[:, 1] > 8) & (q[:, 1] < 2040)
    v = (1 - mn[np.round(q[sel, 1]).astype(int), np.round(q[sel, 0]).astype(int)]) / noise
    # baseline: random positions
    rr = np.random.default_rng(0).integers(20, 2028, (2000, 2))
    vb = (1 - mn[rr[:, 0], rr[:, 1]]) / noise
    print("sigma", sig, "noise", noise, "n", sel.sum(), "pct true >3,4,5,6:", [(v > t).mean().round(2) for t in (3, 4, 5, 6)],
          "random:", [(vb > t).mean().round(3) for t in (3, 4, 5, 6)])
    for lo, hi in ((20, 30), (30, 45), (45, 60)):
        k = (T[sel, 2] >= lo) & (T[sel, 2] < hi)
        print("   d", lo, hi, k.sum(), "median depth/noise", np.median(v[k]) if k.any() else None)
