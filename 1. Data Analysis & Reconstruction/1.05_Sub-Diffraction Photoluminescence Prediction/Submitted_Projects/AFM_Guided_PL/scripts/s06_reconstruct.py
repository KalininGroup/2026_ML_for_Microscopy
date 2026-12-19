import json
import numpy as np
import cv2
from scipy import ndimage

# --- settings ---
D = "data/"
R = "results/"
AFM_UM = (20.0, 10.0)
COARSE = (32, 64)                 # GP residual grid (rows, cols) = 0.3125 um nodes
SIG_N = [25.0, 35.0, 45.0, 60.0, 80.0]      # PL noise sd (counts)
TAU = [25.0, 50.0, 100.0, 200.0]            # GP residual amplitude (counts)
ELL = [0.5, 1.0, 2.0, 4.0]                  # GP length scale (um)
BETA_SD = 1000.0                  # weak prior on standardised feature weights
NBX, NBY, NFOLD = 8, 4, 5         # spatial blocks (2.5 um) and folds
SEED = 0

# --- load operator and maps ---
fw = np.load(R + "forward.npz")
F = fw["F"]
y = fw["pl_obs"]
px = fw["px"]
py = fw["py"]
topo_f = fw["topo_f"]
kp = np.load(R + "kpfm_on_topo.npz")
tfp = np.load(D + "tfp.npy").astype(np.float64)
shift = np.load(D + "shift.npy").astype(np.float64)
ny, nx = topo_f.shape

# --- feature maps on the AFM grid ---
topo_s = ndimage.gaussian_filter(topo_f, 1.0)
curv = -ndimage.laplace(ndimage.gaussian_filter(topo_f, 2.0))   # + on ridges
gy_, gx_ = np.gradient(topo_s)
slope = np.hypot(gx_, gy_)
pot = ndimage.median_filter(kp["kpfm_pot"], 3)
phase = ndimage.gaussian_filter(kp["kpfm_phase"], 1.0)
tfp_s = ndimage.gaussian_filter(tfp, 0.7)       # tfp is per-pixel noisy
shift_s = ndimage.gaussian_filter(shift, 0.7)
tr = np.load(R + "trefm_transient_maps.npz")
depth_s = ndimage.gaussian_filter(tr["trefm_depth_hz"], 0.7)
taus_s = ndimage.gaussian_filter(np.log(tr["trefm_tau_slow_us"]), 0.7)
betas_s = ndimage.gaussian_filter(tr["trefm_beta_slow"], 0.7)
maps = {"trefm_depth": depth_s, "trefm_log_tau_slow": taus_s, "trefm_beta_slow": betas_s,
        "topo": topo_s, "tfp": tfp_s, "shift": shift_s, "curv": curv,
        "slope": slope, "kpfm_pot": pot, "kpfm_phase": phase}
std_maps = {}
for k, v in maps.items():
    std_maps[k] = (v - v.mean()) / v.std()

# --- models: feature list and whether to add the GP residual ---
models = {
    "M0_GP_only": ([], True),
    "M1_topo_tfp_shift": (["topo", "tfp", "shift"], False),
    "M2_all_features": (["topo", "tfp", "shift", "curv", "slope", "kpfm_pot",
                         "kpfm_phase"], False),
    "M3_all_features_GP": (["topo", "tfp", "shift", "curv", "slope", "kpfm_pot",
                            "kpfm_phase"], True),
    "M4_M3_plus_transients_GP": (["topo", "tfp", "shift", "curv", "slope", "kpfm_pot",
                                  "kpfm_phase", "trefm_depth", "trefm_log_tau_slow",
                                  "trefm_beta_slow"], True),
    "M5_transients_only_GP": (["trefm_depth", "trefm_log_tau_slow", "trefm_beta_slow"], True),
}

# --- bilinear upsampling matrix U: coarse GP nodes -> AFM pixels ---
cr, cc = COARSE
U = np.zeros((ny * nx, cr * cc))
for i in range(cr * cc):
    e = np.zeros(cr * cc, np.float32)
    e[i] = 1.0
    U[:, i] = cv2.resize(e.reshape(cr, cc), (nx, ny), interpolation=cv2.INTER_LINEAR).ravel()
gyc, gxc = np.mgrid[0:cr, 0:cc]
node_x = (gxc.ravel() + 0.5) * AFM_UM[0] / cc
node_y = (gyc.ravel() + 0.5) * AFM_UM[1] / cr
node_d2 = (node_x[:, None] - node_x[None, :]) ** 2 + (node_y[:, None] - node_y[None, :]) ** 2
FU = F @ U

# --- spatial block folds on PL pixels ---
bx = np.clip((px / AFM_UM[0] * NBX).astype(int), 0, NBX - 1)
by = np.clip((py / AFM_UM[1] * NBY).astype(int), 0, NBY - 1)
block = by * NBX + bx
rng = np.random.default_rng(SEED)
fold_of_block = rng.permutation(np.arange(NBX * NBY) % NFOLD)
fold = fold_of_block[block]

ymean = y.mean()
yc = y - ymean
summary = {}
for mname, (flist, use_gp) in models.items():
    # --- design: intercept + features (AFM grid) ---
    cols = [np.ones(ny * nx)] + [std_maps[k].ravel() for k in flist]
    Phi = np.stack(cols, 1)
    Gphi = F @ Phi
    nb = Phi.shape[1]
    taus = TAU if use_gp else [0.0]
    ells = ELL if use_gp else [1.0]

    # --- hyperparameters by log marginal likelihood on all PL pixels ---
    best = None
    for sn in SIG_N:
        for tau in taus:
            for ell in ells:
                C = Gphi @ Gphi.T * BETA_SD ** 2
                if tau > 0:
                    K = tau ** 2 * np.exp(-node_d2 / (2 * ell ** 2))
                    C = C + FU @ K @ FU.T
                C = C + sn ** 2 * np.eye(len(y))
                L = np.linalg.cholesky(C)
                a = np.linalg.solve(L, yc)
                lml = -0.5 * a @ a - np.log(np.diag(L)).sum()
                if best is None or lml > best[0]:
                    best = (float(lml), sn, tau, ell)
    lml, sn, tau, ell = best
    K = tau ** 2 * np.exp(-node_d2 / (2 * ell ** 2)) if tau > 0 else None

    # --- spatial block cross-validation with fixed hyperparameters ---
    pred = np.zeros(len(y))
    psd = np.zeros(len(y))
    for f in range(NFOLD):
        tr = fold != f
        te = fold == f
        Ctr = Gphi[tr] @ Gphi[tr].T * BETA_SD ** 2 + sn ** 2 * np.eye(tr.sum())
        Cte_tr = Gphi[te] @ Gphi[tr].T * BETA_SD ** 2
        Cte = Gphi[te] @ Gphi[te].T * BETA_SD ** 2 + sn ** 2 * np.eye(te.sum())
        if K is not None:
            Ctr = Ctr + FU[tr] @ K @ FU[tr].T
            Cte_tr = Cte_tr + FU[te] @ K @ FU[tr].T
            Cte = Cte + FU[te] @ K @ FU[te].T
        sol = np.linalg.solve(Ctr, yc[tr])
        pred[te] = Cte_tr @ sol + ymean
        v = np.diag(Cte) - np.einsum("ij,ji->i", Cte_tr, np.linalg.solve(Ctr, Cte_tr.T))
        psd[te] = np.sqrt(np.maximum(v, 1e-9))
    res = y - pred
    z = res / psd
    cv = {"R2": float(1 - res.var() / y.var()), "RMSE": float(np.sqrt((res ** 2).mean())),
          "cover_1sd": float((np.abs(z) < 1).mean()),
          "cover_2sd": float((np.abs(z) < 2).mean()),
          "NLL": float(np.mean(0.5 * z ** 2 + np.log(psd) + 0.5 * np.log(2 * np.pi)))}

    # --- full posterior on the AFM grid: mean and per-pixel sd of true PL ---
    C = Gphi @ Gphi.T * BETA_SD ** 2 + sn ** 2 * np.eye(len(y))
    Bc = Phi @ Gphi.T * BETA_SD ** 2           # cov(X_afm, y)
    prior_var = (Phi ** 2).sum(1) * BETA_SD ** 2
    if K is not None:
        C = C + FU @ K @ FU.T
        UK = U @ K
        Bc = Bc + UK @ FU.T
        prior_var = prior_var + (UK * U).sum(1)
    Ci = np.linalg.inv(C)
    Xmean = Bc @ (Ci @ yc) + ymean
    Xvar = prior_var - np.einsum("ij,jk,ik->i", Bc, Ci, Bc)
    Xsd = np.sqrt(np.maximum(Xvar, 0))
    beta_post = (BETA_SD ** 2) * Gphi.T @ (Ci @ yc)
    fit_in = F @ Xmean

    np.savez(R + "recon_%s.npz" % mname, Xmean=Xmean.reshape(ny, nx),
             Xsd=Xsd.reshape(ny, nx), cv_pred=pred, cv_sd=psd, fold=fold,
             fit_in=fit_in, beta=beta_post)
    summary[mname] = {"features": flist, "gp": use_gp, "sigma_n": sn, "tau": tau,
                      "ell_um": ell, "logML": lml, "cv": cv,
                      "beta_std_units": dict(zip(["intercept"] + flist,
                                                 [float(b) for b in beta_post])),
                      "in_sample_R2": float(1 - (y - fit_in).var() / y.var())}
    print(mname, json.dumps(summary[mname]["cv"]), "| logML %.1f" % lml,
          "| sn %.0f tau %.0f ell %.1f" % (sn, tau, ell))

json.dump(summary, open(R + "model_summary.json", "w"), indent=1)
print("weights (counts per 1 sd of feature), M3:")
print(json.dumps(summary["M3_all_features_GP"]["beta_std_units"], indent=1))
