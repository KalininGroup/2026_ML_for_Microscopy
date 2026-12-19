import math, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import bench
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import det3
LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
PIX = 2.936
M = np.array([[0.10739117, 0.99614264], [0.99650049, -0.10978715]])
M = M / np.sqrt(abs(np.linalg.det(M)))
c0 = np.array([-981.11878467, -825.19666281])
img = np.load(LAB + "t3e1_ref.npy").astype(float)
n = img.shape[0]
half = n * PIX / 2
ps = sk._particles("MgO_Au_ZnO_powder", c0[0] - half + 100, c0[1] - half + 100, c0[0] + half - 100, c0[1] + half - 100)
c = det3.flat(img, 200)
noise = 1.4826 * np.median(np.abs(c - np.median(c)))
print("pixel noise", noise)
yy, xx = np.mgrid[0:n, 0:n]
rows = []
for p in ps:
    X = np.array([p["x_nm"], p["y_nm"]]) - c0
    q = M @ X / PIX + (n - 1) / 2   # col,row
    col, row = q
    r = max(1.5, 0.3 * p["equivalent_diameter_nm"] / PIX)
    x0, x1 = int(col - r - 1), int(col + r + 2); y0, y1 = int(row - r - 1), int(row + r + 2)
    sub = c[y0:y1, x0:x1]
    g = (np.hypot(xx[y0:y1, x0:x1] - col, yy[y0:y1, x0:x1] - row) <= r)
    rows.append((p["population"], p["equivalent_diameter_nm"], float(sub[g].mean()), int(g.sum())))
for pop in ("MgO cube", "ZnO rod", "Au sphere"):
    sel = [r for r in rows if r[0] == pop]
    d = np.array([r[1] for r in sel]); con = np.array([r[2] for r in sel]); npx = np.array([r[3] for r in sel])
    print(pop)
    for lo, hi in ((0, 8), (8, 12), (12, 16), (16, 20), (20, 25), (25, 30), (30, 40), (40, 60), (60, 100)):
        s = (d >= lo) & (d < hi)
        if s.sum():
            snr = -con[s] / (noise / np.sqrt(npx[s]))
            print("  eqd %d-%d  n=%d  contrast med %.4f  matched SNR med %.1f (p10 %.1f)" % (lo, hi, s.sum(), np.median(con[s]), np.median(snr), np.percentile(snr, 10)))
