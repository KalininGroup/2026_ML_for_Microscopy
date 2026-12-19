import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
F = np.load(LAB + "u6_frames_209.npy").astype(float)
C0 = np.load(LAB + "u4_C.npy")[0]            # aperture-in contrast at the same wanted particles (548)
T = np.load(LAB + "t5truth_209.npy")
dzs = [0, -3000, 3000, -8000, 8000]
px = 1.745 * 2
n = 2048
W = T[T[:, 4] > 0]
pos = (W[:, :2] + 0.5) / 2.0 - 0.5
dia = W[:, 2]
ok = (pos[:, 0] > 60) & (pos[:, 0] < n - 60) & (pos[:, 1] > 60) & (pos[:, 1] < n - 60)
pos, dia = pos[ok], dia[ok]
allp = (T[:, :2] + 0.5) / 2.0 - 0.5
rng = np.random.default_rng(2)
rad = np.maximum(0.5 * dia / px * 0.9, 1.5)
invisible = C0 > -0.01          # wanted particles with no contrast with the aperture in
print("wanted", len(pos), "invisible with aperture in:", int(invisible.sum()))


def meas(r, y, x, rd):
    R = int(np.ceil(2.5 * rd)) + 1
    y0, y1, x0, x1 = int(round(y)) - R, int(round(y)) + R + 1, int(round(x)) - R, int(round(x)) + R + 1
    if y0 < 0 or x0 < 0 or y1 > n or x1 > n:
        return (np.nan, np.nan)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(yy - y, xx - x)
    sub = r[y0:y1, x0:x1]
    far = sub[(rr >= 1.7 * rd) & (rr <= 2.5 * rd)].mean()
    return (sub[rr <= 0.7 * rd].mean() - far, sub[(rr >= 0.9 * rd) & (rr <= 1.3 * rd)].mean() - far)


nr = 1500
ry, rx = rng.uniform(100, n - 100, nr), rng.uniform(100, n - 100, nr)
rn = rng.choice(rad, nr)
near = np.zeros(nr, bool)
for i in range(0, nr, 300):
    d = np.hypot(ry[i:i + 300, None] - allp[None, :, 0], rx[i:i + 300, None] - allp[None, :, 1])
    near[i:i + 300] = (d < 3 * 0.5 * np.maximum(T[None, :, 2], 40) / px).any(axis=1)
ry, rx, rn = ry[~near], rx[~near], rn[~near]
print("null positions", len(ry))
for k, dz in enumerate(dzs):
    a = F[k]
    r = a / ndi.gaussian_filter(a, 40) - 1.0
    if k > 0:
        g0 = ndi.gaussian_filter(F[0] / ndi.gaussian_filter(F[0], 40) - 1, 3)
        g1 = ndi.gaussian_filter(r, 3)
        sh, _, _ = phase_cross_correlation(g0 - g0.mean(), g1 - g1.mean(), upsample_factor=4)
        sh = -np.asarray(sh)
    else:
        sh = np.zeros(2)
    M = np.array([meas(r, y + sh[0], x + sh[1], rd) for y, x, rd in zip(pos[:, 0], pos[:, 1], rad)])
    N = np.array([meas(r, y, x, rd) for y, x, rd in zip(ry, rx, rn)])
    line = "dz %6d shift (%.1f,%.1f) px | " % (dz, sh[0], sh[1])
    for j, nm in ((0, "inner"), (1, "ring")):
        nj = N[:, j][~np.isnan(N[:, j])]
        t99 = np.percentile(np.abs(nj), 99)
        mj = M[:, j]
        vis = np.abs(mj) > t99
        line += "%s: null|99%%|=%.2f%% wanted>|t| all %.2f, invisible-at-aperture %.2f | " % (nm, 100 * t99, np.nanmean(vis), np.nanmean(vis[invisible]))
    print(line, flush=True)
