import json
import numpy as np
import cv2
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f08_synthetic.png"
AFM_UM = (20.0, 10.0)
COARSE = (32, 64)
SIG_N = 60.0
TAU, ELL = 50.0, 2.0              # M3 hyperparameters from s06
TAU0, ELL0 = 200.0, 0.5           # M0 hyperparameters from s06
BETA_SD = 1000.0
FINE_TAU, FINE_ELL = 40.0, 0.3    # unmodelled fine texture for the misspecified truth
PSF_TEST = [0.45, 0.60, 0.75]
SEED = 1

# --- load ---
fw = np.load(R + "forward.npz")
F = fw["F"]
px = fw["px"]
py = fw["py"]
topo_f = fw["topo_f"]
y_real = fw["pl_obs"]
kp = np.load(R + "kpfm_on_topo.npz")
summ = json.load(open(R + "model_summary.json"))
tfp = np.load(D + "tfp.npy").astype(np.float64)
shift = np.load(D + "shift.npy").astype(np.float64)
ny, nx = topo_f.shape
rng = np.random.default_rng(SEED)

# --- same features as s06 ---
maps = {"topo": ndimage.gaussian_filter(topo_f, 1.0),
        "tfp": ndimage.gaussian_filter(tfp, 0.7),
        "shift": ndimage.gaussian_filter(shift, 0.7),
        "curv": -ndimage.laplace(ndimage.gaussian_filter(topo_f, 2.0))}
gy_, gx_ = np.gradient(maps["topo"])
maps["slope"] = np.hypot(gx_, gy_)
maps["kpfm_pot"] = ndimage.median_filter(kp["kpfm_pot"], 3)
maps["kpfm_phase"] = ndimage.gaussian_filter(kp["kpfm_phase"], 1.0)
flist = summ["M3_all_features_GP"]["features"]
cols = [np.ones(ny * nx)]
for k in flist:
    v = maps[k]
    cols.append(((v - v.mean()) / v.std()).ravel())
Phi = np.stack(cols, 1)
beta_true = np.array(list(summ["M3_all_features_GP"]["beta_std_units"].values()))

# --- coarse GP grid and fine-grid distances ---
cr, cc = COARSE
U = np.zeros((ny * nx, cr * cc))
for i in range(cr * cc):
    e = np.zeros(cr * cc, np.float32)
    e[i] = 1.0
    U[:, i] = cv2.resize(e.reshape(cr, cc), (nx, ny), interpolation=cv2.INTER_LINEAR).ravel()
gyc, gxc = np.mgrid[0:cr, 0:cc]
nxu = (gxc.ravel() + 0.5) * AFM_UM[0] / cc
nyu = (gyc.ravel() + 0.5) * AFM_UM[1] / cr
nd2 = (nxu[:, None] - nxu[None, :]) ** 2 + (nyu[:, None] - nyu[None, :]) ** 2
yy, xx = np.mgrid[0:ny, 0:nx]
ax_um = (xx.ravel() + 0.5) * AFM_UM[0] / nx
ay_um = (yy.ravel() + 0.5) * AFM_UM[1] / ny

# --- synthetic truths on the AFM grid ---
K_true = TAU ** 2 * np.exp(-nd2 / (2 * ELL ** 2))
s_true = np.linalg.cholesky(K_true + 1e-6 * np.eye(len(nd2))) @ rng.standard_normal(len(nd2))
base = 1700.0 + Phi @ beta_true + U @ s_true
# fine texture: GP at 0.3 um drawn on the full AFM grid via spectral filtering of white noise
wn = rng.standard_normal((ny, nx))
fine = ndimage.gaussian_filter(wn, FINE_ELL / (AFM_UM[0] / nx) / np.sqrt(2))
fine = fine / fine.std() * FINE_TAU
truths = {"A_in_model": base, "B_plus_unmodelled_texture": base + fine.ravel()}

# --- reconstruct each truth with M0 and M3 ---
results = {}
recon_store = {}
for tname, X in truths.items():
    ysim = F @ X + SIG_N * rng.standard_normal(F.shape[0])
    yc = ysim - ysim.mean()
    for mname in ["M0", "M3"]:
        if mname == "M3":
            Pm = Phi
            K = TAU ** 2 * np.exp(-nd2 / (2 * ELL ** 2))
        else:
            Pm = Phi[:, :1]
            K = TAU0 ** 2 * np.exp(-nd2 / (2 * ELL0 ** 2))
        G = F @ Pm
        FU = F @ U
        UK = U @ K
        C = G @ G.T * BETA_SD ** 2 + FU @ K @ FU.T + SIG_N ** 2 * np.eye(len(ysim))
        Bc = Pm @ G.T * BETA_SD ** 2 + UK @ FU.T
        pv = (Pm ** 2).sum(1) * BETA_SD ** 2 + (UK * U).sum(1)
        Ci = np.linalg.inv(C)
        mu = Bc @ (Ci @ yc) + ysim.mean()
        sd = np.sqrt(np.maximum(pv - np.einsum("ij,jk,ik->i", Bc, Ci, Bc), 0))
        err = X - mu
        # detail = what the PSF removes: truth minus its PSF-blurred self
        Xi = X.reshape(ny, nx)
        mui = mu.reshape(ny, nx)
        sg_px = 0.6 / (AFM_UM[0] / nx)
        det_t = Xi - ndimage.gaussian_filter(Xi, sg_px)
        det_m = mui - ndimage.gaussian_filter(mui, sg_px)
        results[tname + "|" + mname] = {
            "RMSE_highres": float(np.sqrt((err ** 2).mean())),
            "corr_highres": float(np.corrcoef(X, mu)[0, 1]),
            "corr_subPSF_detail": float(np.corrcoef(det_t.ravel(), det_m.ravel())[0, 1]),
            "cover_1sd": float((np.abs(err / sd) < 1).mean()),
            "cover_2sd": float((np.abs(err / sd) < 2).mean())}
        recon_store[tname + "|" + mname] = (mui, sd.reshape(ny, nx))
        print(tname, mname, json.dumps(results[tname + "|" + mname]))

# --- PSF sensitivity on the real data: rebuild F at other sigmas, M3 posterior mean ---
d2 = (px[:, None] - ax_um[None, :]) ** 2 + (py[:, None] - ay_um[None, :]) ** 2
box_var = 0.5 ** 2 / 12.0
yc = y_real - y_real.mean()
ref = np.load(R + "recon_M3_all_features_GP.npz")["Xmean"].ravel()
sens = {}
for sgp in PSF_TEST:
    Fs = np.exp(-d2 / (2 * (sgp ** 2 + box_var)))
    Fs /= Fs.sum(1, keepdims=True)
    G = Fs @ Phi
    FU = Fs @ U
    K = TAU ** 2 * np.exp(-nd2 / (2 * ELL ** 2))
    UK = U @ K
    C = G @ G.T * BETA_SD ** 2 + FU @ K @ FU.T + SIG_N ** 2 * np.eye(len(y_real))
    Bc = Phi @ G.T * BETA_SD ** 2 + UK @ FU.T
    mu = Bc @ np.linalg.solve(C, yc) + y_real.mean()
    sens[str(sgp)] = {"corr_with_ref": float(np.corrcoef(mu, ref)[0, 1]),
                      "rms_diff": float(np.sqrt(((mu - ref) ** 2).mean()))}
    print("psf sigma", sgp, sens[str(sgp)])

json.dump({"synthetic": results, "psf_sensitivity": sens},
          open(R + "synthetic_sensitivity.json", "w"), indent=1)

# --- figure: truth B, M0, M3, M3 error / sd ---
Xb = truths["B_plus_unmodelled_texture"].reshape(ny, nx)
lo, hi = np.percentile(Xb, [1, 99.5])
fig, axs = plt.subplots(1, 4, figsize=(22, 3.6))
show = [("Synthetic truth B (with unmodelled 0.3 um texture)", Xb, "inferno", lo, hi),
        ("M0 recon (no AFM)", recon_store["B_plus_unmodelled_texture|M0"][0], "inferno", lo, hi),
        ("M3 recon (AFM-guided)", recon_store["B_plus_unmodelled_texture|M3"][0], "inferno", lo, hi)]
mu3, sd3 = recon_store["B_plus_unmodelled_texture|M3"]
show.append(("M3 |error| / sd", np.abs(Xb - mu3) / sd3, "viridis", 0, 3))
for a, (t, img, cm, vmin, vmax) in zip(axs, show):
    im = a.imshow(img, origin="lower", extent=[0, 20, 0, 10], cmap=cm, vmin=vmin, vmax=vmax)
    a.set_title(t, fontsize=10)
    fig.colorbar(im, ax=a, shrink=0.8)
fig.tight_layout()
fig.savefig(FIG, dpi=85)
print("saved", FIG)
