import json
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

# --- settings ---
D = "raw/FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/"
OUT = "results/brass_geometry.json"
OUT_NPZ = "results/brass_geometry.npz"
PX_UM = 27.8688 / 1000      # SEM/BSD pixel (um), from the stored 27.87 um frame
SMOOTH = 2.0               # px, smoothing before gradients (AFM is interpolated 1.7x)
EDGE = 15                  # px dropped next to the AFM field edge
HP = 120                   # px, high-pass for height comparison (AFM processing removes long waves)
SEARCH = 150               # px, registration search half-width

# --- load: four BSD quadrants, SE, AFM height aligned onto the SEM grid ---
q = {}
for k in ("NE", "NW", "SE", "SW"):
    q[k] = tifffile.imread(D + "SEM_BSD_AFM/bsd_%s.tif" % k).astype(float)
    q[k] = np.where(np.isfinite(q[k]), q[k], np.nanmedian(q[k]))     # 2246 missing pixels
se = tifffile.imread(D + "SEM_BSD_AFM/sem_secondary_electron.tif").astype(float)
afm = np.load(D + "SEM_BSD_AFM/afm_height_trace_processed_feature_aligned_to_sem.npy").astype(float)
afm_r = np.load(D + "SEM_BSD_AFM/afm_height_retrace_processed_feature_aligned_to_sem.npy").astype(float)
sfs = tifffile.imread(D + "SEM_BSD_AFM/height_shape_from_shading_processed.tif").astype(float)
valid = np.isfinite(afm) & np.isfinite(afm_r)
valid = ndi.binary_erosion(valid, iterations=EDGE)

# --- BSD: sum is composition (+ some relief), normalised differences are surface slopes ---
tot = q["NE"] + q["NW"] + q["SE"] + q["SW"]
gx = ((q["NE"] + q["SE"]) - (q["NW"] + q["SW"])) / tot       # east minus west
gy = ((q["NE"] + q["NW"]) - (q["SE"] + q["SW"])) / tot       # north minus south
gx = ndi.gaussian_filter(gx, SMOOTH)
gy = ndi.gaussian_filter(gy, SMOOTH)

# --- AFM slopes on the same grid (trace and retrace averaged where both exist) ---
h = 0.5 * (afm + afm_r)
hf = np.where(np.isfinite(h), h, 0.0)
hs = ndi.gaussian_filter(hf, SMOOTH)
ay, ax = np.gradient(hs, PX_UM)                              # um / um, rows go down (south)
ay = -ay                                                     # north-positive, like gy

# --- refine the stored feature registration: gradient magnitude does not depend on detector orientation ---
gm = np.hypot(gx, gy)
am = np.hypot(ax, ay)
vi = ndi.binary_erosion(valid, iterations=5)
Am = np.where(vi, (am - am[vi].mean()) / am[vi].std(), 0)
Bm = (gm - gm.mean()) / gm.std()
cc = fftconvolve(Bm, Am[::-1, ::-1], mode="same") / vi.sum()
c0 = np.array(cc.shape) // 2
sub = cc[c0[0] - SEARCH:c0[0] + SEARCH, c0[1] - SEARCH:c0[1] + SEARCH]
iy, ix = np.unravel_index(sub.argmax(), sub.shape)
best = (-1.0, None)
for sg in (1, -1):
    shift = np.array([sg * (iy - SEARCH), sg * (ix - SEARCH)], float)
    am2 = ndi.shift(am, shift, order=1)
    v2 = ndi.shift(valid.astype(float), shift, order=0) > 0.5
    r = np.corrcoef(am2[v2], gm[v2])[0, 1]
    if r > best[0]:
        best = (r, shift)
shift = best[1]
print("refined AFM->BSD shift (rows, cols) px:", shift, "gradient-magnitude r %.3f (stored alignment r %.3f)"
      % (best[0], np.corrcoef(am[valid], gm[valid])[0, 1]))
hs0 = hs.copy()
valid0 = valid.copy()
ax = ndi.shift(ax, shift, order=1)
ay = ndi.shift(ay, shift, order=1)
hs = ndi.shift(hs, shift, order=1)
valid = ndi.shift(valid.astype(float), shift, order=0) > 0.5
valid = ndi.binary_erosion(valid, iterations=5)

# --- calibrate: AFM slope = M @ (gx, gy) + c, fitted on the left half, tested on the right ---
yy, xx = np.nonzero(valid)
cut = np.median(xx)
res = {}
for name, tr in (("fit_left_test_right", xx < cut), ("fit_right_test_left", xx >= cut)):
    te = ~tr
    G = np.stack([gx[yy, xx], gy[yy, xx], np.ones(len(yy))], axis=1)
    A = np.stack([ax[yy, xx], ay[yy, xx]], axis=1)
    M = np.linalg.lstsq(G[tr], A[tr], rcond=None)[0]
    pred = G[te] @ M
    r_x = np.corrcoef(pred[:, 0], A[te, 0])[0, 1]
    r_y = np.corrcoef(pred[:, 1], A[te, 1])[0, 1]
    res[name] = {"M": M.round(4).tolist(), "r_slope_x": round(float(r_x), 3), "r_slope_y": round(float(r_y), 3)}
    print(name, res[name])
G = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=1)
M = np.linalg.lstsq(G[valid.ravel()], np.stack([ax[valid], ay[valid]], 1), rcond=None)[0]
px_ = (G @ M[:, 0]).reshape(gx.shape)
py_ = (G @ M[:, 1]).reshape(gx.shape)

# --- integrate calibrated slopes to height (Frankot-Chellappa); score each half with M from the other ---
n = gx.shape[0]
fy = np.fft.fftfreq(n, PX_UM)[:, None]
fx = np.fft.fftfreq(n, PX_UM)[None, :]
den = (2j * np.pi) * (fx ** 2 + fy ** 2)
den[0, 0] = 1.0
hz = hs - ndi.gaussian_filter(np.where(valid, hs, np.nanmean(hs[valid])), HP)
zs = np.where(np.isfinite(sfs), sfs, np.nanmedian(sfs))
zs = zs - ndi.gaussian_filter(zs, HP)
# the inclusion (deepest AFM pit) is scored separately from the polished matrix
incl = ndi.binary_dilation(hz < np.percentile(hz[valid], 1), iterations=25) & valid
Zs = {}
for label, mfit, test in (("M_from_left", xx < cut, xx >= cut), ("M_from_right", xx >= cut, xx < cut), ("M_from_all", xx > -1, xx > -1)):
    Mh = np.linalg.lstsq(G[valid.ravel()][mfit], np.stack([ax[valid], ay[valid]], 1)[mfit], rcond=None)[0]
    p1 = (G @ Mh[:, 0]).reshape(gx.shape)
    p2 = (G @ Mh[:, 1]).reshape(gx.shape)
    num = fx * np.fft.fft2(p1) + (-fy) * np.fft.fft2(p2)
    Zh = np.fft.ifft2(num / den).real
    Zh = Zh - ndi.gaussian_filter(Zh, HP)
    tm = np.zeros_like(valid)
    tm[yy[test], xx[test]] = True
    r_all = np.corrcoef(Zh[tm], hz[tm])[0, 1]
    m2 = tm & ~incl
    r_mat = np.corrcoef(Zh[m2], hz[m2])[0, 1]
    res["height_" + label] = {"r_vs_afm_test_part": round(float(r_all), 3),
                              "r_vs_afm_without_inclusion": round(float(r_mat), 3)}
    print(label, res["height_" + label])
    Zs[label] = Zh
Z = Zs["M_from_all"]
r_sfs = np.corrcoef(zs[valid], hz[valid])[0, 1]
hz0 = hs0 - ndi.gaussian_filter(np.where(valid0, hs0, np.nanmean(hs0[valid0])), HP)
r_sfs0 = np.corrcoef(zs[valid0], hz0[valid0])[0, 1]
r_sfs_m = np.corrcoef(zs[valid & ~incl], hz[valid & ~incl])[0, 1]
k = np.sum(Z[valid] * hz[valid]) / np.sum(Z[valid] ** 2)
rms_err = np.sqrt(np.mean((k * Z[valid] - hz[valid]) ** 2))
res["height"] = {"r_saved_shape_from_shading_vs_afm": round(float(r_sfs), 3),
                 "r_saved_shape_from_shading_vs_afm_stored_alignment": round(float(r_sfs0), 3),
                 "r_saved_shape_from_shading_without_inclusion": round(float(r_sfs_m), 3),
                 "afm_rms_um": round(float(np.std(hz[valid])), 4),
                 "residual_rms_um_after_scale": round(float(rms_err), 4),
                 "registration_shift_px": [round(float(s_), 2) for s_ in shift],
                 "registration_gradient_r": round(float(best[0]), 3)}
print(res["height"])
px_ = (G @ M[:, 0]).reshape(gx.shape)
py_ = (G @ M[:, 1]).reshape(gx.shape)

# --- contrast explanation: what drives the BSD sum and the SE image? ---
cu = np.load(D + "EDS/eds_Cu_map_on_sem_grid.npy").astype(float)
zn = np.load(D + "EDS/eds_Zn_map_on_sem_grid.npy").astype(float)
cuf = ndi.gaussian_filter(cu / (cu + zn), 8)                  # Cu fraction of the two recorded signals
slope = np.hypot(px_, py_)
tot_s = ndi.gaussian_filter(tot, 8)
se_s = ndi.gaussian_filter(se, 8)
sl_s = ndi.gaussian_filter(slope, 8)
X = np.stack([(cuf - cuf.mean()) / cuf.std(), (sl_s - sl_s.mean()) / sl_s.std(), np.ones(n * n)[:n * n].reshape(n, n)], -1)
X = X.reshape(-1, 3)
for nm_, y in (("bsd_sum", tot_s), ("se", se_s)):
    yv = ((y - y.mean()) / y.std()).ravel()
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    r2 = 1 - np.mean((X @ b - yv) ** 2) / np.var(yv)
    res["contrast_" + nm_] = {"beta_cu_fraction": round(float(b[0]), 3), "beta_relief": round(float(b[1]), 3),
                              "r2": round(float(r2), 3)}
    print(nm_, res["contrast_" + nm_])

# --- save ---
json.dump(res, open(OUT, "w"), indent=1)
np.savez_compressed(OUT_NPZ, Z=Z.astype(np.float32), hz=np.where(valid, hz, np.nan).astype(np.float32),
                    zs=zs.astype(np.float32), px=px_.astype(np.float32), py=py_.astype(np.float32),
                    tot=tot.astype(np.float32), cuf=cuf.astype(np.float32), se=se.astype(np.float32),
                    k=k)
print("wrote", OUT, OUT_NPZ)
