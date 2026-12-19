import numpy as np, json
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
lab = np.load(D + "L_403.npy"); print(lab.shape, np.unique(lab, return_counts=True))
W = np.load(D + "W_403.npy"); T = np.load(D + "T_403.npy"); C = np.load(D + "C_403.npy")
from scipy import ndimage as ndi
L, n = ndi.label(lab == 2)
cm = np.array(ndi.center_of_mass(lab == 2, L, range(1, n + 1)))  # (row, col)
ar = ndi.sum(lab == 2, L, range(1, n + 1))
print("components", n, "areas>30:", (ar > 30).sum())
big = cm[ar > 100]
print(big[:6])
# match to truth with candidate maps: X = C + A @ (col-1024, row-1024)*px ; try rotations by brute force angle + flips
px = 3.4904
best = []
for fl in (1, -1):
    for th in np.arange(0, 360, 1.0):
        t = np.deg2rad(th)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, fl])
        q = (big[:, ::-1] - 1024) * px
        X = C + q @ R.T
        d = np.hypot(X[:, None, 0] - T[None, :, 0], X[:, None, 1] - T[None, :, 1]).min(1)
        best.append(((d < 25).sum(), fl, th))
best.sort(reverse=True); print(best[:5], len(big))
