import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
d = np.load(LAB + "e7_d.npy"); T = np.load(LAB + "e7_T.npy"); c = np.load(LAB + "e7_c.npy")
px = 3.4904
g = 1 - ndi.gaussian_filter(d, 1.5) / np.median(d)
g = np.clip(g, 0, 0.2); g -= g.mean()
F = np.fft.fft2(g)
pts0 = (T[:, :2] - c) / px
res = []
for mir in (1,):
    for swap in (1,):
        for deg in np.arange(-12, 1, 1.0):
            th = np.radians(deg)
            A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            q = pts0 * np.array([mir, 1])
            if swap: q = q[:, ::-1]
            q = q @ A.T + 1024
            ok = (q[:, 0] >= 0) & (q[:, 0] < 2047) & (q[:, 1] >= 0) & (q[:, 1] < 2047)
            D = np.zeros((2048, 2048))
            D[np.round(q[ok, 1]).astype(int), np.round(q[ok, 0]).astype(int)] = 1
            D = ndi.gaussian_filter(D, 2)
            C = np.fft.fftshift(np.fft.ifft2(F * np.conj(np.fft.fft2(D))).real)
            sh = np.unravel_index(C.argmax(), C.shape)
            res.append(((C.max() - C.mean()) / C.std(), mir, swap, deg, sh[1] - 1024, sh[0] - 1024))
res.sort(reverse=True)
for r in res[:4]: print(r)
