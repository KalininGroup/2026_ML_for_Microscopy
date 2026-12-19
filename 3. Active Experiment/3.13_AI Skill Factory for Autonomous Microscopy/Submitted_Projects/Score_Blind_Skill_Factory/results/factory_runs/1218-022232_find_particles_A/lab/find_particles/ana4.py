import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "last_img.npy"); P = np.load(LAB + "lastP.npy"); D = np.load(LAB + "lastD.npy")
px = 2.936
t = np.radians(264.0)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
# truth_rel = R @ (-bx, by)  =>  (-bx, by) = R^T truth_rel
M = P @ R  # rows: R^T p
bx = -M[:, 0]; by = M[:, 1]
c = 512 + bx / px; r = 512 + by / px
ok = (c > 8) & (c < 1016) & (r > 8) & (r < 1016)
g = ndi.gaussian_filter(d, 1.5) / ndi.gaussian_filter(d, 40)
noise = 1.4826 * np.median(np.abs(g - np.median(g)))
print("noise", noise, "n in field", ok.sum())
dep = np.zeros(len(P))
for i in np.nonzero(ok)[0]:
    r0, c0 = int(r[i]), int(c[i])
    dep[i] = 1 - g[r0 - 3:r0 + 4, c0 - 3:c0 + 4].min()
for lo, hi in ((0, 10), (10, 15), (15, 20), (20, 30), (30, 60), (60, 200)):
    s = ok & (D >= lo) & (D < hi)
    if s.sum():
        print(lo, hi, s.sum(), "median depth/noise", np.median(dep[s]) / noise, "frac >4", np.mean(dep[s] / noise > 4))
