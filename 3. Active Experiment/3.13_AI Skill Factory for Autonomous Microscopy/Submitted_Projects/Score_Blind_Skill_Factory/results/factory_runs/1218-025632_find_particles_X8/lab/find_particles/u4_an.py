import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
F = np.load(LAB + "u4_frames_209.npy").astype(float)
T = np.load(LAB + "t5truth_209.npy")
px = 1.745 * 2
n = 2048
tilts = [0.0, 3.0, -3.0, 6.0]
W = T[T[:, 4] > 0]
pos = (W[:, :2] + 0.5) / 2.0 - 0.5
dia = W[:, 2]
ok = (pos[:, 0] > 60) & (pos[:, 0] < n - 60) & (pos[:, 1] > 60) & (pos[:, 1] < n - 60)
pos, dia = pos[ok], dia[ok]
print("wanted in frame", len(pos))
R = []
for a in F:
    bg = ndi.gaussian_filter(a, 40)
    R.append(a / bg - 1.0)


def prep(r):
    g = ndi.gaussian_filter(r, 3)
    return g - g.mean()


shifts = [np.zeros(2)]
for k in range(1, len(F)):
    sh, err, _ = phase_cross_correlation(prep(R[0]), prep(R[k]), upsample_factor=4)
    shifts.append(-np.asarray(sh))
    print("tilt", tilts[k], "image shift (row, col) px", -np.asarray(sh), "nm", -np.asarray(sh) * px)


def disc_contrast(r, rc, cc, rad):
    out = []
    for (y, x, rd) in zip(rc, cc, rad):
        Rr = int(np.ceil(2 * rd)) + 1
        y0, y1, x0, x1 = int(round(y)) - Rr, int(round(y)) + Rr + 1, int(round(x)) - Rr, int(round(x)) + Rr + 1
        if y0 < 0 or x0 < 0 or y1 > n or x1 > n:
            out.append(np.nan)
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(yy - y, xx - x)
        sub = r[y0:y1, x0:x1]
        inn = sub[rr <= 0.7 * rd].mean()
        ann = sub[(rr >= 1.3 * rd) & (rr <= 2.0 * rd)].mean()
        out.append(inn - ann)
    return np.array(out)


rad = np.maximum(0.5 * dia / px * 0.9, 1.5)
C = []
for k in range(len(F)):
    c = disc_contrast(R[k], pos[:, 0] + shifts[k][0], pos[:, 1] + shifts[k][1], rad)
    C.append(c)
C = np.array(C)      # tilt x particle
# dark threshold: contrast below -2 % (null 1 % level was -2.4 .. -4 % for the 4096 frame; 2048 frame is smoother)
for thr in (-0.02, -0.04):
    dark = C < thr
    print("dark threshold", thr, "fraction dark per tilt:", np.round(np.nanmean(dark, axis=1), 3))
    d0 = dark[0]
    print("   dark at 0:", d0.mean().round(3), " union(0,+3):", (dark[0] | dark[1]).mean().round(3), " union(0,-3):", (dark[0] | dark[2]).mean().round(3),
          " union(0,+3,-3):", (dark[0] | dark[1] | dark[2]).mean().round(3), " union all:", dark.any(axis=0).mean().round(3))
    print("   of those NOT dark at 0 (n=%d): dark at +3 %.3f, -3 %.3f, +6 %.3f" % ((~d0).sum(), dark[1][~d0].mean(), dark[2][~d0].mean(), dark[3][~d0].mean()))
# depth correlation across tilts (log of -contrast)
for k in (1, 2, 3):
    a0 = np.clip(-C[0], 1e-4, None)
    ak = np.clip(-C[k], 1e-4, None)
    s = ~np.isnan(a0) & ~np.isnan(ak)
    print("corr log-depth tilt0 vs", tilts[k], np.corrcoef(np.log(a0[s]), np.log(ak[s]))[0, 1].round(3))
np.save(LAB + "u4_C.npy", C)
