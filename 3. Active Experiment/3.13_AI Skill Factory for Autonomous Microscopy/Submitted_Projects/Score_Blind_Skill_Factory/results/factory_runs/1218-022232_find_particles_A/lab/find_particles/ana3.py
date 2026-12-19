import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "last_img.npy"); P = np.load(LAB + "lastP.npy"); D = np.load(LAB + "lastD.npy")
px = 2.936
g = ndi.gaussian_filter(d, 2) / ndi.gaussian_filter(d, 40)
lab, n = ndi.label(g < 0.985)
sizes = ndi.sum(np.ones_like(g), lab, range(1, n + 1))
cm = np.array(ndi.center_of_mass(np.ones_like(g), lab, [i + 1 for i in range(n) if sizes[i] > 30]))
B = (cm[:, ::-1] - 512) * px
Q = P[D > 15]
tree = cKDTree(Q)
best = []
for mir in (1, -1):
    for a in np.arange(0, 360, 1.0):
        t = np.radians(a)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        Bt = (B * [mir, 1]) @ R.T
        dd, _ = tree.query(Bt)
        best.append(((dd < 60).sum(), np.median(dd), mir, a))
best.sort(key=lambda r: (-r[0], r[1]))
print(best[:6], len(B))
# also scale
