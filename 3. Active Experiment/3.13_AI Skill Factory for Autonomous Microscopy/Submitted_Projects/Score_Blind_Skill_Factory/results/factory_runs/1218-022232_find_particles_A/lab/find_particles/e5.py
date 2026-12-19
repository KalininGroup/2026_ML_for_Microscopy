import json, numpy as np
from factory.twin import bench
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e3_d.npy")
g = ndi.gaussian_filter(d, 2) / np.median(d)
lab, n = ndi.label(g < 0.93)
idx = range(1, n + 1)
cen = np.array(ndi.center_of_mass(np.ones_like(g), lab, idx))[:, ::-1]  # col,row
sz = ndi.sum(np.ones_like(g), lab, idx)
cen = cen[sz > 25] - 512
print("blobs", len(cen))
cx, cy = 445.2, 1550.4
P = sk._particles("MgO_Au_ZnO_powder", cx - 1600, cy - 1600, cx + 1600, cy + 1600)
P = [p for p in P if p["equivalent_diameter_nm"] > 35]
pts0 = np.array([[(p["x_nm"] - cx) / 2.936, (p["y_nm"] - cy) / 2.936] for p in P])
print(len(P))
best = []
for mir in (1, -1):
    for swap in (0, 1):
        for th in np.radians(np.arange(-180, 180, 1.0)):
            A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            q = pts0 * np.array([mir, 1])
            if swap: q = q[:, ::-1]
            q = q @ A.T
            # offset via pairwise differences voting
            diffs = (cen[:, None, :] - q[None, :, :]).reshape(-1, 2)
            H, xe, ye = np.histogram2d(diffs[:, 0], diffs[:, 1], bins=[np.arange(-100, 101, 4)] * 2)
            i = np.unravel_index(H.argmax(), H.shape)
            best.append((H.max(), mir, swap, np.degrees(th), xe[i[0]], ye[i[1]]))
best.sort(reverse=True)
for b in best[:8]:
    print(b)
