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
FIG = "fig/f11_robustness.png"
AFM_UM = (20.0, 10.0)
COARSE = (32, 64)
BETA_SD = 1000.0
SIG_N, TAU, ELL = 60.0, 50.0, 2.0          # M3 hyperparameters from s06 (marginal likelihood)
GRID_SN = [35.0, 45.0, 60.0, 80.0]          # nested CV: re-chosen inside each training fold
GRID_TAU = [25.0, 50.0, 100.0]
GRID_ELL = [1.0, 2.0, 4.0]
NFOLD = 5
SEED = 0
# registration perturbations: (label, dx_um, dy_um, rotation_deg, psf_sigma_um)
PERTURB = [("reference", 0, 0, 0, 0.60), ("shift x +0.25 um", 0.25, 0, 0, 0.60),
           ("shift x -0.25 um", -0.25, 0, 0, 0.60), ("shift y +0.25 um", 0, 0.25, 0, 0.60),
           ("shift y -0.25 um", 0, -0.25, 0, 0.60), ("rotate +1 deg", 0, 0, 1.0, 0.60),
           ("rotate -1 deg", 0, 0, -1.0, 0.60), ("PSF 0.45 um", 0, 0, 0, 0.45),
           ("PSF 0.75 um", 0, 0, 0, 0.75)]

# --- load ---
fw = np.load(R + "forward.npz")
y = fw["pl_obs"]
px0 = fw["px"]
py0 = fw["py"]
topo_f = fw["topo_f"]
kp = np.load(R + "kpfm_on_topo.npz")
summ = json.load(open(R + "model_summary.json"))
tfp = np.load(D + "tfp.npy").astype(np.float64)
shift = np.load(D + "shift.npy").astype(np.float64)
ny, nx = topo_f.shape

# --- M3 features exactly as in s06 ---
maps = {"topo": ndimage.gaussian_filter(topo_f, 1.0),
        "tfp": ndimage.gaussian_filter(tfp, 0.7),
        "shift": ndimage.gaussian_filter(shift, 0.7),
        "curv": -ndimage.laplace(ndimage.gaussian_filter(topo_f, 2.0))}
gy_, gx_ = np.gradient(maps["topo"])
maps["slope"] = np.hypot(gx_, gy_)
maps["kpfm_pot"] = ndimage.median_filter(kp["kpfm_pot"], 3)
maps["kpfm_phase"] = ndimage.gaussian_filter(kp["kpfm_phase"], 1.0)
cols = [np.ones(ny * nx)]
for k in summ["M3_all_features_GP"]["features"]:
    v = maps[k]
    cols.append(((v - v.mean()) / v.std()).ravel())
Phi = np.stack(cols, 1)

# --- GP basis ---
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
yc = y - y.mean()
rng = np.random.default_rng(SEED)

out = {"perturbation": [], "nested_cv": {}, "large_blocks": {}}
ref_map = None
for label, dxu, dyu, rot, sg in PERTURB:
    # --- perturbed PL pixel positions and operator ---
    th = np.deg2rad(rot)
    xr = 10.0 + (px0 - 10.0) * np.cos(th) - (py0 - 5.0) * np.sin(th) + dxu
    yr = 5.0 + (px0 - 10.0) * np.sin(th) + (py0 - 5.0) * np.cos(th) + dyu
    d2 = (xr[:, None] - ax_um[None, :]) ** 2 + (yr[:, None] - ay_um[None, :]) ** 2
    F = np.exp(-d2 / (2 * (sg ** 2 + 0.5 ** 2 / 12.0)))
    F /= F.sum(1, keepdims=True)
    G = F @ Phi
    FU = F @ U
    K = TAU ** 2 * np.exp(-nd2 / (2 * ELL ** 2))
    # --- 5-fold spatial block CV (2.5 um blocks), fixed hyperparameters ---
    bx = np.clip((xr / 20.0 * 8).astype(int), 0, 7)
    by = np.clip((yr / 10.0 * 4).astype(int), 0, 3)
    fold = np.random.default_rng(SEED).permutation(np.arange(32) % NFOLD)[by * 8 + bx]
    Call = G @ G.T * BETA_SD ** 2 + FU @ K @ FU.T
    pred = np.zeros(len(y))
    for f in range(NFOLD):
        tr = fold != f
        te = fold == f
        Ct = Call[np.ix_(tr, tr)] + SIG_N ** 2 * np.eye(tr.sum())
        pred[te] = Call[np.ix_(te, tr)] @ np.linalg.solve(Ct, yc[tr]) + y.mean()
    r2 = 1 - np.var(y - pred) / np.var(y)
    # --- full-data map for this perturbation ---
    Cf = Call + SIG_N ** 2 * np.eye(len(y))
    Bc = Phi @ G.T * BETA_SD ** 2 + (U @ K) @ FU.T
    mu = Bc @ np.linalg.solve(Cf, yc) + y.mean()
    if ref_map is None:
        ref_map = mu
    rmap = float(np.corrcoef(mu, ref_map)[0, 1])
    out["perturbation"].append({"label": label, "cv_R2": float(r2), "map_corr_with_ref": rmap,
                                "map_rms_diff": float(np.sqrt(np.mean((mu - ref_map) ** 2)))})
    print("%-18s CV R2 %.3f | map corr with reference %.3f" % (label, r2, rmap))
    if label == "reference":
        F_ref, G_ref, FU_ref, fold_ref, xr_ref = F, G, FU, fold, xr

# --- nested CV: hyperparameters chosen by marginal likelihood on training pixels only ---
for scheme in ["2.5 um blocks (5-fold)", "5 um vertical strips (4-fold)"]:
    if scheme.startswith("2.5"):
        fold = fold_ref
        nf = NFOLD
    else:
        fold = np.clip((xr_ref / 5.0).astype(int), 0, 3)
        nf = 4
    pred = np.zeros(len(y))
    psd = np.zeros(len(y))
    chosen = []
    for f in range(nf):
        tr = fold != f
        te = fold == f
        best = None
        for tau in GRID_TAU:
            for ell in GRID_ELL:
                K = tau ** 2 * np.exp(-nd2 / (2 * ell ** 2))
                Cbase = G_ref @ G_ref.T * BETA_SD ** 2 + FU_ref @ K @ FU_ref.T
                for sn in GRID_SN:
                    Ct = Cbase[np.ix_(tr, tr)] + sn ** 2 * np.eye(tr.sum())
                    L = np.linalg.cholesky(Ct)
                    a = np.linalg.solve(L, yc[tr] - yc[tr].mean())
                    lml = -0.5 * a @ a - np.log(np.diag(L)).sum()
                    if best is None or lml > best[0]:
                        best = (lml, sn, tau, ell, Cbase)
        _, sn, tau, ell, Cbase = best
        chosen.append([sn, tau, ell])
        Ct = Cbase[np.ix_(tr, tr)] + sn ** 2 * np.eye(tr.sum())
        Ctt = Cbase[np.ix_(te, tr)]
        pred[te] = Ctt @ np.linalg.solve(Ct, yc[tr]) + y.mean()
        v = np.diag(Cbase[np.ix_(te, te)]) + sn ** 2 - np.einsum(
            "ij,ji->i", Ctt, np.linalg.solve(Ct, Ctt.T))
        psd[te] = np.sqrt(np.maximum(v, 1e-9))
    z = (y - pred) / psd
    out["nested_cv"][scheme] = {"R2": float(1 - np.var(y - pred) / np.var(y)),
                                "RMSE": float(np.sqrt(np.mean((y - pred) ** 2))),
                                "cover_1sd": float(np.mean(np.abs(z) < 1)),
                                "cover_2sd": float(np.mean(np.abs(z) < 2)),
                                "chosen_sn_tau_ell": chosen}
    print("nested CV, %s: R2 %.3f, RMSE %.1f, coverage %.2f / %.2f, chosen %s"
          % (scheme, out["nested_cv"][scheme]["R2"], out["nested_cv"][scheme]["RMSE"],
             out["nested_cv"][scheme]["cover_1sd"], out["nested_cv"][scheme]["cover_2sd"], chosen))

json.dump(out, open(R + "robustness.json", "w"), indent=1)

# --- figure ---
fig, axs = plt.subplots(1, 2, figsize=(14, 4.2))
labs = [p["label"] for p in out["perturbation"]]
axs[0].barh(labs, [p["cv_R2"] for p in out["perturbation"]], color="tab:orange")
axs[0].axvline(summ["M0_GP_only"]["cv"]["R2"], color="tab:blue", ls="--", label="M0 (no AFM)")
axs[0].set_xlabel("block-CV R2 of M3")
axs[0].set_xlim(0, 1)
axs[0].legend(fontsize=8)
axs[0].set_title("Registration and PSF perturbations")
axs[1].barh(labs, [p["map_corr_with_ref"] for p in out["perturbation"]], color="tab:green")
axs[1].set_xlim(0.8, 1.0)
axs[1].set_xlabel("correlation of sub-diffraction map with reference")
axs[1].set_title("Map stability")
fig.tight_layout()
fig.savefig(FIG, dpi=85)
print("saved", FIG)
