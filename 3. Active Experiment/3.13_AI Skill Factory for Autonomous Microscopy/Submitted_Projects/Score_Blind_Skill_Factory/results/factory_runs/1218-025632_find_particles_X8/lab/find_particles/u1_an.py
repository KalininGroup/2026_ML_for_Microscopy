import json
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
meta = json.load(open(LAB + "t5meta_99.json"))
print(meta["params"], meta["check"], meta["px"], meta["n"])
T5 = np.load(LAB + "t5truth_99.npy")      # q_row, q_col (4096 frame), d, asp, want, L, dd, X, Y
T7 = np.load(LAB + "t7_truthmat_99.npy")  # x, y, mat, shape, d, eulers
F = np.load(LAB + "t7_frames_99.npy")
print(T5.shape, T7.shape, F.shape)
want = T5[:, 4] > 0
print("wanted", want.sum(), "mats among wanted", np.unique(T7[want, 2], return_counts=True), "shapes", np.unique(T7[want, 3], return_counts=True))
n = 2048
k = meta["n"] / n
tilts = [(0, 0), (0.003, 0), (0.006, 0), (0, 0.006), (-0.006, 0), (0.012, 0)]
sg = 2.0
for fi in range(F.shape[0]):
    a = F[fi].astype(float)
    bg = ndi.gaussian_filter(a, 40)
    g = ndi.gaussian_filter(a / bg - 1.0, sg)
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    z = -g / mad
    vals = []
    for i in np.where(want)[0]:
        r, c = T5[i, 0] / k, T5[i, 1] / k
        ri, ci = int(round(r)), int(round(c))
        if 5 <= ri < n - 5 and 5 <= ci < n - 5:
            vals.append((i, z[ri - 1:ri + 2, ci - 1:ci + 2].mean()))
    v = np.array([x[1] for x in vals])
    idx = np.array([x[0] for x in vals])
    print("frame", fi, tilts[fi], "mad %.4f" % mad, "n", len(v), "frac z>3: %.2f  z>2: %.2f  median z %.2f  mean z %.2f" % ((v > 3).mean(), (v > 2).mean(), np.median(v), v.mean()),
          "| bright side frac z<-2: %.2f" % (v < -2).mean())
    for mt in np.unique(T7[want, 2]):
        s = T7[idx, 2] == mt
        if s.sum() > 3:
            print("     mat", int(mt), "n", int(s.sum()), "z>3 %.2f z>2 %.2f median %.2f" % ((v[s] > 3).mean(), (v[s] > 2).mean(), np.median(v[s])))
