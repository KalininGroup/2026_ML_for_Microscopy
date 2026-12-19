import sys, itertools
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
seed = sys.argv[1]
a = np.load(LAB + "img_%s_0.6.npy" % seed)
T = np.load(LAB + "truth_%s.npy" % seed)
px = 2.936
g = ndi.gaussian_filter(a, 1.5) - ndi.gaussian_filter(a, 25)
mad = np.median(np.abs(g)) * 1.4826
lab = measure.label(g < -4 * mad)
pts = []
for r in measure.regionprops(lab):
    if r.area >= 6:
        cy, cx = r.centroid
        pts.append(((cx - 511.5) * px, (cy - 511.5) * px, r.area))
pts = np.array(pts)
print("blobs", len(pts))
for swap in (0, 1):
    for sx in (1, -1):
        for sy in (1, -1):
            q = pts[:, :2][:, ::-1] if swap else pts[:, :2]
            X = np.c_[sx * q[:, 0], sy * q[:, 1]]
            n = 0
            for x, y in X:
                if np.min(np.hypot(T[:, 0] - x, T[:, 1] - y)) < 20:
                    n += 1
            print("swap", swap, sx, sy, "matched", n)
