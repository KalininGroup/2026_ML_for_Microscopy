import math, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
# seed 193 start: stage centre + offset (from the earlier run of exp2 printed nothing: recompute with prepare-free values)
# centre_nm of the true view is not stored: estimate it by matching big objects instead -> use cross-check with shifts
import json
P = np.array([[-0.9959, 0.09], [-0.09, -0.9959]])
from factory.twin import twin
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', 193)
    cx, cy = truth['centre_nm'][0] + truth['offset_nm'][0], truth['centre_nm'][1] + truth['offset_nm'][1]
print('centre', cx, cy)
px = 3.490
ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
want = [p for p in ps if 20 <= p["equivalent_diameter_nm"] <= 60 and ("L" not in p["size_nm"] or p["size_nm"]["L"] / p["size_nm"]["d"] <= 1.6)]
for fn in sys.argv[1].split(","):
    a = np.load(LAB + fn).astype(float)
    n = a.shape[0]
    r = a / ndi.gaussian_filter(a, 40) - 1
    h = 14
    for lo, hi in ((20, 30), (30, 45), (45, 60)):
        stack, k = np.zeros((2 * h + 1, 2 * h + 1)), 0
        for p in want:
            d = p["equivalent_diameter_nm"]
            if not (lo <= d < hi):
                continue
            q = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
            qp = -(P @ q) / px
            row, col = (n - 1) / 2 + qp[0], (n - 1) / 2 + qp[1]
            R, C = int(round(row)), int(round(col))
            if h < R < n - h - 1 and h < C < n - h - 1:
                stack += r[R - h:R + h + 1, C - h:C + h + 1]
                k += 1
        stack /= max(k, 1)
        yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
        rr = np.hypot(yy, xx)
        prof = [round(float(stack[(rr >= i) & (rr < i + 2)].mean()) * 100, 3) for i in range(0, 14, 2)]
        print(fn, "d %d-%d n=%d" % (lo, hi, k), "radial profile of mean contrast (%%) r=0,2,..:", prof, "single-px noise %.2f%%" % (100 * r.std()))
