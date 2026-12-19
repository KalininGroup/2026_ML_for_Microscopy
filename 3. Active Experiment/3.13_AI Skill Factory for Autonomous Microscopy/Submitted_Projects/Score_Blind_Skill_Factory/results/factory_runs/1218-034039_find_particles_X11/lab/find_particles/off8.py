import json, sys, math
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1]); key = "n1024_t2.0"
z = np.load(LAB + "e3_seed%d.npz" % seed, allow_pickle=True)
mt = json.loads(str(z["mt_" + key]))
a = z[key].astype(float); H = a.shape[0]; px = 3006.49877956964 / H; c0 = (H - 1) / 2
cen = np.array(mt["centre_nm"]); parts = mt["objects"]["particles"]
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts]); D = np.array([p["equivalent_diameter_nm"] for p in parts])
bg = ndi.gaussian_filter(a, 40); r = a / bg - 1
rs = ndi.gaussian_filter(r, 1.5); sig = 1.4826 * np.median(np.abs(rs - np.median(rs)))
big = D > 15
res = []
for th in np.arange(80, 88.01, 0.25):
    t = math.radians(th)
    Rm = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) @ np.diag([1, -1])
    q = (P[big] - cen) @ Rm.T / px + c0
    col, row = q[:, 0], q[:, 1]
    ok = (col > 5) & (col < H - 6) & (row > 5) & (row < H - 6)
    best = -1e9
    sc = []
    for dr in range(-6, 7, 2):
        for dc in range(-6, 7, 2):
            v = ndi.map_coordinates(rs, [row[ok] + dr, col[ok] + dc], order=1)
            sc.append((-v.mean() / sig, dr, dc))
    res.append((max(sc), th))
res.sort(key=lambda t: -t[0][0])
print("seed", seed, "top angles (score, dr, dc), theta:", [(round(s[0], 2), s[1], s[2], th) for s, th in res[:6]])
