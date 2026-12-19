import json
import numpy as np
import cv2
import igor2.binarywave as bw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f02_registration.png"
AFM_UM = (20.0, 10.0)
PL_PIX_UM = 0.5
MARGIN_UM = 0.25        # keep PL pixels whose centre is this far inside the AFM frame
SIG_GRID = np.arange(0.20, 0.81, 0.05)   # PSF sigma refit through the real operator

# --- load ---
reg = json.load(open(R + "registration.json"))
topo = np.load(D + "topo.npy").astype(np.float64)
tfp = np.load(D + "tfp.npy").astype(np.float64)
shift = np.load(D + "shift.npy").astype(np.float64)
raw = np.loadtxt(D + "PL_brightness_raw.txt")
roi = np.load(D + "PL_brightness_ROI.npy")
ny, nx = topo.shape
dx_um = AFM_UM[0] / nx
dy_um = AFM_UM[1] / ny

# --- plane-flatten topography ---
yy, xx = np.mgrid[0:ny, 0:nx]
A = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
coef = np.linalg.lstsq(A, topo.ravel(), rcond=None)[0]
topo_f = topo - (A @ coef).reshape(ny, nx)

# --- map every raw PL pixel centre into AFM micrometres (same chain as s03) ---
UPS = reg["UPS"]
W = reg["raw_w_shape"][1]
M = cv2.getRotationMatrix2D(tuple(reg["centre"]), reg["angle"], reg["scale"])
rr, cc = np.mgrid[0:raw.shape[0], 0:raw.shape[1]]
xw = (cc + 0.5) * UPS - 0.5
yw = (rr + 0.5) * UPS - 0.5
if reg["flip"]:
    xw = (W - 1) - xw
xr = M[0, 0] * xw + M[0, 1] * yw + M[0, 2]
yr = M[1, 0] * xw + M[1, 1] * yw + M[1, 2]
x_um = (xr - reg["loc"][0] + 0.5) * reg["work_um"]
y_um = (yr - reg["loc"][1] + 0.5) * reg["work_um"]

# --- keep PL pixels that sit inside the AFM frame ---
inside = (x_um > MARGIN_UM) & (x_um < AFM_UM[0] - MARGIN_UM)
inside &= (y_um > MARGIN_UM) & (y_um < AFM_UM[1] - MARGIN_UM)
px = x_um[inside]
py = y_um[inside]
pl_obs = raw[inside]
print("PL pixels inside AFM frame:", inside.sum())

# --- AFM pixel centres (um) ---
ax_um = (xx.ravel() + 0.5) * dx_um
ay_um = (yy.ravel() + 0.5) * dy_um

# --- pixel-box half-width in the AFM frame: the PL pixel is rotated by ~275 deg ---
# box of 0.5 um integrated along rotated axes; approximate by its rotation-averaged
# variance added to the Gaussian PSF (box variance = w^2/12 per axis).
box_var = PL_PIX_UM ** 2 / 12.0

# --- distances PL centre -> AFM pixel (dense; 800 x 8192 is small) ---
dxm = px[:, None] - ax_um[None, :]
dym = py[:, None] - ay_um[None, :]
d2 = dxm ** 2 + dym ** 2

# --- refit PSF sigma through the operator using the best affine map of topo/tfp/shift ---
feats = np.c_[np.ones(nx * ny), topo_f.ravel(), tfp.ravel(), shift.ravel()]
scan = []
for sg in SIG_GRID:
    var = sg ** 2 + box_var
    Fm = np.exp(-d2 / (2.0 * var))
    Fm /= Fm.sum(1, keepdims=True)
    G = Fm @ feats
    beta = np.linalg.lstsq(G, pl_obs, rcond=None)[0]
    res = pl_obs - G @ beta
    r2 = 1.0 - res.var() / pl_obs.var()
    scan.append((float(sg), float(r2)))
    print("sigma_psf %.2f um  R2(PL ~ F[topo,tfp,shift]) = %.4f" % (sg, r2))
scan_r2 = np.array([s[1] for s in scan])
sig_best = scan[int(np.argmax(scan_r2))][0]

# --- final operator ---
var = sig_best ** 2 + box_var
F = np.exp(-d2 / (2.0 * var))
F /= F.sum(1, keepdims=True)
np.savez(R + "forward.npz", F=F, pl_obs=pl_obs, px=px, py=py, inside=inside,
         sigma_psf_um=sig_best, scan=np.array(scan), topo_f=topo_f)
print("best sigma_psf (um):", sig_best, " FWHM (um):", 2.3548 * sig_best)

# --- check against Rajiv's pre-aligned ROI: resample raw onto ROI-like 0.5 um grid ---
# ROI pixel (r, c) -> AFM um assumed at ((c+0.5)*0.5, (r+0.5)*0.4545)
gx = (np.arange(roi.shape[1]) + 0.5) * AFM_UM[0] / roi.shape[1]
gy = (np.arange(roi.shape[0]) + 0.5) * AFM_UM[1] / roi.shape[0]
GX, GY = np.meshgrid(gx, gy)
dd = (GX.ravel()[:, None] - x_um.ravel()[None, :]) ** 2
dd += (GY.ravel()[:, None] - y_um.ravel()[None, :]) ** 2
nn = np.argmin(dd, 1)
mine = raw.ravel()[nn].reshape(roi.shape)
r_roi = np.corrcoef(mine.ravel(), roi.ravel())[0, 1]
best_r = r_roi
best_off = (0, 0)
for oy in range(-3, 4):
    for ox in range(-3, 4):
        a = np.roll(np.roll(mine, oy, 0), ox, 1)[3:-3, 3:-3]
        b = roi[3:-3, 3:-3]
        r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        if r > best_r:
            best_r = r
            best_off = (oy, ox)
print("corr(my registration, provided ROI) = %.3f ; best with shift %s = %.3f"
      % (r_roi, best_off, best_r))

# --- forward-projected AFM features vs PL (visual check) ---
G = F @ feats
beta = np.linalg.lstsq(G, pl_obs, rcond=None)[0]
fit = G @ beta
fig, axs = plt.subplots(1, 3, figsize=(18, 5))
sc0 = axs[0].scatter(px, py, c=pl_obs, s=40, marker="s", cmap="inferno")
axs[0].set_title("Measured PL pixels in AFM frame")
sc1 = axs[1].scatter(px, py, c=fit, s=40, marker="s", cmap="inferno")
axs[1].set_title("F[ b0 + b1 topo + b2 tfp + b3 shift ]")
axs[2].imshow(topo_f * 1e9, origin="lower", extent=[0, 20, 0, 10], cmap="gray")
axs[2].scatter(px, py, c=pl_obs, s=12, marker="s", cmap="inferno", alpha=0.45)
axs[2].set_title("PL pixel centres over flattened topography")
for a in axs:
    a.set_xlim(0, 20)
    a.set_ylim(0, 10)
    a.set_aspect("equal")
    a.set_xlabel("x (um)")
fig.colorbar(sc0, ax=axs[0], shrink=0.6)
fig.colorbar(sc1, ax=axs[1], shrink=0.6)
fig.tight_layout()
fig.savefig(FIG, dpi=80)
print("saved", FIG)
