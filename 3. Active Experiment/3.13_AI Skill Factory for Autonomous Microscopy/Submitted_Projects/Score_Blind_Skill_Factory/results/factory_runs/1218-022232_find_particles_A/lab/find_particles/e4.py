import json, numpy as np
from factory.twin import bench
from scipy import ndimage as ndi
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e3_d.npy")
g = ndi.gaussian_filter(d, 2) / np.median(d)
lab, n = ndi.label(g < 0.9)
cen = np.array(ndi.center_of_mass(np.ones_like(g), lab, range(1, n + 1)))  # (row, col)
sz = ndi.sum(np.ones_like(g), lab, range(1, n + 1))
keep = sz > 30
cen = cen[keep]
print("dark blobs", len(cen), cen[:10])
cx, cy = 445.2 , 1550.4  # centre_nm (true)
P = sk._particles("MgO_Au_ZnO_powder", cx - 1600, cy - 1600, cx + 1600, cy + 1600)
big = [p for p in P if p["equivalent_diameter_nm"] > 40]
print(len(P), len(big))
px = 2.936
tfs = {"x,y": lambda u, v: (u, v), "y,x": lambda u, v: (v, u), "-x,y": lambda u, v: (-u, v), "x,-y": lambda u, v: (u, -v),
       "-x,-y": lambda u, v: (-u, -v), "-y,x": lambda u, v: (-v, u), "y,-x": lambda u, v: (v, -u), "-y,-x": lambda u, v: (-v, -u)}
for k, tf in tfs.items():
    pts = np.array([tf((p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px) for p in P]) + 512  # (col,row)
    cnt = 0
    for r, c in cen:
        dd = np.hypot(pts[:, 0] - c, pts[:, 1] - r)
        cnt += dd.min() < 6
    print(k, cnt, "of", len(cen))
for r, c in cen:
    print("blob row col", round(r), round(c))
for p in sorted(P, key=lambda p: -p["equivalent_diameter_nm"])[:8]:
    print(p["population"], round(p["x_nm"] - cx), round(p["y_nm"] - cy), p["equivalent_diameter_nm"], p["size_nm"])
