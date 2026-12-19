import numpy as np
from scipy import ndimage as ndi
OUT = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
seed = 140
d = np.load(OUT + "e3_%d_img.npy" % seed).astype(float)
pts = np.load(OUT + "e3_%d_truth.npy" % seed)
b = ndi.gaussian_filter(d, 1.2) - ndi.gaussian_filter(d, 6)
mad = 1.4826 * np.median(np.abs(b - np.median(b)))
z = -b / mad
mx = ndi.maximum_filter(z, size=5)
for k in (7, 9):
    pk = np.argwhere((z == mx) & (z > k))[:, ::-1].astype(float)
    print("k", k, len(pk), len(pts))
    for name, T in [("id", lambda p: p[:, :2]), ("flipy", lambda p: np.c_[p[:, 0], 1024 - p[:, 1]]),
                    ("flipx", lambda p: np.c_[1024 - p[:, 0], p[:, 1]]), ("swap", lambda p: p[:, [1, 0]]),
                    ("rot180", lambda p: 1024 - p[:, :2])]:
        Q = T(pts)
        diffs = (pk[:, None, :] - Q[None, :, :]).reshape(-1, 2)
        H, xe, ye = np.histogram2d(diffs[:, 0], diffs[:, 1], bins=[np.arange(-1000, 1001, 4), np.arange(-1000, 1001, 4)])
        i = np.unravel_index(H.argmax(), H.shape)
        print(name, H.max(), xe[i[0]], ye[i[1]], "median", np.median(H), "p99.9", np.percentile(H, 99.9))
