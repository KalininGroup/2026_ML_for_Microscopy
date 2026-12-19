import json, numpy as np
from factory.twin import bench
from scipy import ndimage as ndi
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e3_d.npy")
g = 1 - ndi.gaussian_filter(d, 1.5) / np.median(d)
g = np.clip(g, 0, 0.2)
g -= g.mean()
cx, cy = 445.2, 1550.4
P = sk._particles("MgO_Au_ZnO_powder", cx - 1700, cy - 1700, cx + 1700, cy + 1700)
P = [p for p in P if p["equivalent_diameter_nm"] > 25]
pts0 = np.array([[(p["x_nm"] - cx) / 2.936, (p["y_nm"] - cy) / 2.936] for p in P])
print(len(P))
F = np.fft.fft2(g)
res = []
for mir in (1, -1):
    for swap in (0, 1):
        for deg in np.arange(-180, 180, 1.0):
            th = np.radians(deg)
            A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            q = pts0 * np.array([mir, 1])
            if swap: q = q[:, ::-1]
            q = q @ A.T + 512
            ok = (q[:, 0] >= 0) & (q[:, 0] < 1024) & (q[:, 1] >= 0) & (q[:, 1] < 1024)
            D = np.zeros((1024, 1024))
            D[np.round(q[ok, 1]).astype(int) % 1024, np.round(q[ok, 0]).astype(int) % 1024] = 1
            D = ndi.gaussian_filter(D, 2)
            C = np.fft.ifft2(F * np.conj(np.fft.fft2(D))).real
            C = np.fft.fftshift(C)
            sh = np.unravel_index(C.argmax(), C.shape)
            z = (C.max() - C.mean()) / C.std()
            res.append((z, mir, swap, deg, sh[1] - 512, sh[0] - 512))
res.sort(reverse=True)
for r in res[:8]:
    print(r)
