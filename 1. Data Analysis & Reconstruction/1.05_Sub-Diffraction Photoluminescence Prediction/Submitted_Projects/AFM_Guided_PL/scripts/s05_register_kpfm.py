import numpy as np
import cv2
import igor2.binarywave as bw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f03_kpfm_registration.png"
KP_UM = 20.0
AFM_UM = (20.0, 10.0)
ANGLES = np.arange(-8.0, 8.01, 0.25)
SCALES = [0.96, 0.98, 1.0, 1.02, 1.04]

# --- load ---
topo = np.load(D + "topo.npy").astype(np.float64)
w = bw.load(D + "wrinkle_region_kpfm.ibw")["wave"]["wData"]
kh = w[:, :, 0].T.astype(np.float64)      # rows = y, cols = x
kphase = w[:, :, 2].T.astype(np.float64)
kpot = w[:, :, 3].T.astype(np.float64)
ny, nx = topo.shape

# --- flatten both heights: plane for topo, line-by-line for KPFM (has line jumps) ---
yy, xx = np.mgrid[0:ny, 0:nx]
A = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
coef = np.linalg.lstsq(A, topo.ravel(), rcond=None)[0]
topo_f = topo - (A @ coef).reshape(ny, nx)
kh_f = kh - np.median(kh, 1, keepdims=True)
kpot_f = kpot - np.median(kpot, 1, keepdims=True)
kphase_f = kphase - np.median(kphase, 1, keepdims=True)

# --- bring topo to KPFM pixel size (0.078 um) to use as template ---
kpix = KP_UM / kh.shape[1]
tw = int(round(AFM_UM[0] / kpix))
th = int(round(AFM_UM[1] / kpix))
tmpl = cv2.resize(topo_f, (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32)
src = kh_f.astype(np.float32)
centre = (src.shape[1] / 2.0, src.shape[0] / 2.0)

# --- search rotation x scale, both flips ---
best = (-2.0, None)
for flip in [0, 1]:
    s0 = src[:, ::-1].copy() if flip else src
    for ang in ANGLES:
        for scl in SCALES:
            M = cv2.getRotationMatrix2D(centre, float(ang), float(scl))
            rot = cv2.warpAffine(s0, M, (s0.shape[1], s0.shape[0]))
            res = cv2.matchTemplate(rot, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best[0]:
                best = (mx, (flip, float(ang), scl, loc))
print("KPFM->topo best NCC %.3f flip %d angle %.2f scale %.2f loc %s" % (best[0], *best[1]))

# --- warp every KPFM channel onto the topo grid ---
flip, ang, scl, loc = best[1]
M = cv2.getRotationMatrix2D(centre, ang, scl)
out = {}
for name, img in [("kpfm_height", kh_f), ("kpfm_phase", kphase_f), ("kpfm_pot", kpot_f)]:
    s0 = img[:, ::-1].copy() if flip else img
    rot = cv2.warpAffine(s0.astype(np.float32), M, (s0.shape[1], s0.shape[0]))
    crop = rot[loc[1]:loc[1] + th, loc[0]:loc[0] + tw]
    out[name] = cv2.resize(crop, (nx, ny), interpolation=cv2.INTER_AREA)
np.savez(R + "kpfm_on_topo.npz", ncc=best[0], flip=flip, angle=ang, scale=scl,
         loc=np.array(loc), **out)

# --- figure ---
fig, axs = plt.subplots(1, 4, figsize=(20, 3.6))
show = [("topo (flattened)", topo_f), ("KPFM height, registered", out["kpfm_height"]),
        ("KPFM potential, registered", out["kpfm_pot"]),
        ("KPFM phase, registered", out["kpfm_phase"])]
for a, (t, img) in zip(axs, show):
    lo, hi = np.percentile(img, [1, 99])
    a.imshow(img, origin="lower", extent=[0, 20, 0, 10], vmin=lo, vmax=hi)
    a.set_title(t)
fig.tight_layout()
fig.savefig(FIG, dpi=80)
print("saved", FIG)
