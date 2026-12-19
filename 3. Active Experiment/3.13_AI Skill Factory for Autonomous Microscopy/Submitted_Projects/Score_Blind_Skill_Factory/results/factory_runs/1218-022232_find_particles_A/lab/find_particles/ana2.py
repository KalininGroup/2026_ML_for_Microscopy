import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "last_img.npy"); P = np.load(LAB + "lastP.npy"); D = np.load(LAB + "lastD.npy")
px = 2.936
g = ndi.gaussian_filter(d, 2) / ndi.gaussian_filter(d, 40)
lab, n = ndi.label(g < 0.985)
sizes = ndi.sum(np.ones_like(g), lab, range(1, n + 1))
cm = np.array(ndi.center_of_mass(np.ones_like(g), lab, [i + 1 for i in range(n) if sizes[i] > 30]))
print("blobs", len(cm))
B = (cm[:, ::-1] - 512) * px  # (x_img, y_img) nm
print(B[:8])
big = D > 20
Q = P[big]
for sw in (0, 1):
    for sx in (1, -1):
        for sy in (1, -1):
            T = Q[:, ::-1] if sw else Q
            T = T * [sx, sy]
            # difference histogram
            dif = (T[None, :, :] - B[:, None, :]).reshape(-1, 2)
            H, xe, ye = np.histogram2d(dif[:, 0], dif[:, 1], bins=[np.arange(-3000, 3001, 40)] * 2)
            i = np.unravel_index(H.argmax(), H.shape)
            print(sw, sx, sy, "peak count", H.max(), "mean", H.mean().round(2), "offset", xe[i[0]], ye[i[1]])
