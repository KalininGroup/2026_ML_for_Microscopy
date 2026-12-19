import json
import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
meta = json.load(open(LAB + "t5meta_99.json"))
P = np.array(meta["P"])
Xc = np.array(meta["Xc"])
F = np.load(LAB + "t7_frames_99.npy").astype(float)
TM = np.load(LAB + "t7_truthmat_99.npy")
px = 3.49041504
n = 2048
mats = ["Au", "MgO", "ZnO"]
shapes = ["cube", "rod", "sphere"]
tl = [(0, 0), (0.003, 0), (0.006, 0), (0, 0.006), (-0.006, 0), (0.012, 0)]


def zmap(a, s=1.2):
    bg = ndi.gaussian_filter(a, 25)
    r = a / np.maximum(bg, 1) - 1
    z = ndi.gaussian_filter(r, s)
    m_ = 1.4826 * np.median(np.abs(z - np.median(z)))
    return z / m_


Z0 = zmap(F[0])
for k in (1, 4):
    sh, _, _ = phase_cross_correlation(ndi.gaussian_filter(F[0] / ndi.gaussian_filter(F[0], 25), 2), ndi.gaussian_filter(F[k] / ndi.gaussian_filter(F[k], 25), 2), upsample_factor=10)
    print("tilt", tl[k], "shift of frame vs frame0 (row, col px)", sh)
rows = []
for t in TM:
    X = t[:2]
    q = -(P @ (X - Xc)) / px
    rows.append([q[0] + (n - 1) / 2, q[1] + (n - 1) / 2])
rows = np.array(rows)
sel = (rows[:, 0] > 12) & (rows[:, 0] < n - 12) & (rows[:, 1] > 12) & (rows[:, 1] < n - 12)
TMs, R = TM[sel], rows[sel]
print("particles in frame", len(TMs))
res = {}
for k in (0, 1, 4):
    Z = zmap(F[k])
    zm = np.array([Z[int(round(r[0])) - 2:int(round(r[0])) + 3, int(round(r[1])) - 2:int(round(r[1])) + 3].min() for r in R])
    res[k] = zm
vis0 = res[0] < -5
for mi, mn in enumerate(mats):
    for si, sn in enumerate(shapes):
        s = (TMs[:, 2] == mi) & (TMs[:, 3] == si)
        if s.sum() == 0:
            continue
        for lo, hi in ((0, 20), (20, 40), (40, 1000)):
            ss = s & (TMs[:, 4] >= lo) & (TMs[:, 4] < hi)
            if ss.sum() < 3:
                continue
            print("%s %s d %3d-%4d: n %4d | visible(z<-5) tilt0 %3.0f%%  tilt+0.003 %3.0f%%  tilt-0.006 %3.0f%%  union %3.0f%%" % (
                mn, sn, lo, hi, ss.sum(), 100 * np.mean(res[0][ss] < -5), 100 * np.mean(res[1][ss] < -5), 100 * np.mean(res[4][ss] < -5),
                100 * np.mean((res[0][ss] < -5) | (res[1][ss] < -5) | (res[4][ss] < -5))))
# among particles invisible at tilt 0: fraction becoming visible in the other tilts
inv0 = res[0] >= -5
print("invisible at tilt 0: %d; visible at +0.003: %.0f%%, at -0.003: %.0f%%, either: %.0f%%" % (
    inv0.sum(), 100 * np.mean(res[1][inv0] < -5), 100 * np.mean(res[4][inv0] < -5), 100 * np.mean((res[1][inv0] < -5) | (res[4][inv0] < -5))))
big = TMs[:, 4] >= 30
inv0b = inv0 & big
print("big (>=30nm) invisible at tilt0: %d; visible at +0.003 %.0f%%, -0.003 %.0f%%, either %.0f%%" % (
    inv0b.sum(), 100 * np.mean(res[1][inv0b] < -5), 100 * np.mean(res[4][inv0b] < -5), 100 * np.mean((res[1][inv0b] < -5) | (res[4][inv0b] < -5))))
