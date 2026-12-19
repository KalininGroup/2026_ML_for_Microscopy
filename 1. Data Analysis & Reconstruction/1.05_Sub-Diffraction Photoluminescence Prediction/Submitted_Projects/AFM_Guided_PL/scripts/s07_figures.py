import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.interpolate import griddata

# --- settings ---
R = "results/"
FIG = "fig/"
EXT = [0, 20, 0, 10]
LINE_Y_UM = 3.0                  # horizontal cut across the wrinkles
BAND_UM = 0.35                   # PL pixels within this distance of the cut are shown
CMAP = "inferno"

# --- load ---
fw = np.load(R + "forward.npz")
y = fw["pl_obs"]
px = fw["px"]
py = fw["py"]
topo_f = fw["topo_f"]
m0 = np.load(R + "recon_M0_GP_only.npz")
m3 = np.load(R + "recon_M3_all_features_GP.npz")
summ = json.load(open(R + "model_summary.json"))
ny, nx = topo_f.shape
vlo, vhi = np.percentile(m3["Xmean"], [1, 99.5])

# --- figure 1: measured vs reconstructions ---
fig, axs = plt.subplots(2, 3, figsize=(19, 7.5))
a = axs[0, 0]
sc = a.scatter(px, py, c=y, s=52, marker="s", cmap=CMAP, vmin=vlo, vmax=vhi)
a.set_title("Measured PL (0.5 um pixels, registered)")
fig.colorbar(sc, ax=a, shrink=0.75, label="counts")
a = axs[0, 1]
im = a.imshow(m0["Xmean"], origin="lower", extent=EXT, cmap=CMAP, vmin=vlo, vmax=vhi)
a.set_title("M0: deconvolution only (no AFM)  CV R2=%.2f" % summ["M0_GP_only"]["cv"]["R2"])
fig.colorbar(im, ax=a, shrink=0.75)
a = axs[0, 2]
im = a.imshow(m3["Xmean"], origin="lower", extent=EXT, cmap=CMAP, vmin=vlo, vmax=vhi)
a.set_title("M3: AFM-guided sub-diffraction PL  CV R2=%.2f"
            % summ["M3_all_features_GP"]["cv"]["R2"])
fig.colorbar(im, ax=a, shrink=0.75)
a = axs[1, 0]
im = a.imshow(topo_f * 1e9, origin="lower", extent=EXT, cmap="gray")
a.axhline(LINE_Y_UM, color="cyan", lw=1.2)
a.set_title("Topography (nm), cyan = line profile")
fig.colorbar(im, ax=a, shrink=0.75)
a = axs[1, 1]
im = a.imshow(m3["Xsd"], origin="lower", extent=EXT, cmap="viridis")
a.set_title("M3 per-pixel uncertainty (1 sd, counts)")
fig.colorbar(im, ax=a, shrink=0.75)

# --- line profile with 2-sd band ---
a = axs[1, 2]
row = int(LINE_Y_UM / 10.0 * ny)
xs = (np.arange(nx) + 0.5) * 20.0 / nx
mu = m3["Xmean"][row]
sd = m3["Xsd"][row]
a.fill_between(xs, mu - 2 * sd, mu + 2 * sd, color="tab:orange", alpha=0.25, label="M3 +/-2 sd")
a.plot(xs, mu, color="tab:orange", lw=2, label="M3 mean")
a.plot(xs, m0["Xmean"][row], color="tab:blue", lw=2, label="M0 (no AFM)")
near = np.abs(py - LINE_Y_UM) < BAND_UM
a.scatter(px[near], y[near], color="k", s=18, zorder=5, label="measured PL pixels")
t = topo_f[row] * 1e9
t_scaled = (t - t.min()) / (t.max() - t.min()) * (vhi - vlo) * 0.4 + vlo
a.plot(xs, t_scaled, color="gray", lw=1, ls="--", label="topography (scaled)")
a.set_xlabel("x (um)")
a.set_ylabel("PL (counts)")
a.set_title("Line profile at y = %.1f um" % LINE_Y_UM)
a.legend(fontsize=8, loc="upper left")
for a in axs.ravel()[:5]:
    a.set_xlabel("x (um)")
fig.tight_layout()
fig.savefig(FIG + "f04_reconstruction.png", dpi=90)
print("saved f04")

# --- figure 2: CV parity + calibration per model ---
names = list(summ.keys())
fig, axs = plt.subplots(1, 5, figsize=(22, 4.2))
for a, n in zip(axs[:4], names):
    r = np.load(R + "recon_%s.npz" % n)
    a.errorbar(y, r["cv_pred"], yerr=r["cv_sd"], fmt="o", ms=2, alpha=0.3, lw=0.5)
    a.plot([1350, 2100], [1350, 2100], "k--", lw=1)
    a.set_title("%s\nblock-CV R2=%.2f RMSE=%.0f" % (n, summ[n]["cv"]["R2"],
                                                   summ[n]["cv"]["RMSE"]), fontsize=9)
    a.set_xlabel("measured PL (held out)")
    a.set_ylabel("predicted")
a = axs[4]
qs = np.linspace(0.05, 0.99, 30)
for n in names:
    r = np.load(R + "recon_%s.npz" % n)
    z = np.abs((y - r["cv_pred"]) / r["cv_sd"])
    emp = [(z < norm.ppf(0.5 + q / 2)).mean() for q in qs]
    a.plot(qs, emp, label=n.split("_")[0])
a.plot([0, 1], [0, 1], "k--", lw=1)
a.set_xlabel("nominal interval coverage")
a.set_ylabel("observed coverage (held out)")
a.set_title("Uncertainty calibration")
a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG + "f05_cv_calibration.png", dpi=90)
print("saved f05")

# --- figure 3: feature weights (physics readout) ---
b = summ["M3_all_features_GP"]["beta_std_units"]
keys = [k for k in b if k != "intercept"]
fig, a = plt.subplots(figsize=(7, 3.6))
vals = [b[k] for k in keys]
cols = ["tab:red" if v > 0 else "tab:blue" for v in vals]
a.barh(keys, vals, color=cols)
a.axvline(0, color="k", lw=0.8)
a.set_xlabel("PL change per 1 sd of feature (counts)")
a.set_title("M3 learned PL-AFM relation")
fig.tight_layout()
fig.savefig(FIG + "f06_weights.png", dpi=90)
print("saved f06")

# --- plain exports for the challenge's expected outputs ---
os.makedirs("outputs", exist_ok=True)
yy, xx = np.mgrid[0:ny, 0:nx]
gx = (xx + 0.5) * 20.0 / nx
gy = (yy + 0.5) * 10.0 / ny
pl_reg = griddata(np.c_[px, py], y, (gx, gy), method="linear")
np.save("outputs/registered_PL_on_AFM_grid.npy", pl_reg)
np.save("outputs/topography_flattened_m.npy", topo_f)
np.save("outputs/subdiffraction_PL_mean.npy", m3["Xmean"])
np.save("outputs/subdiffraction_PL_sd.npy", m3["Xsd"])
np.savetxt("outputs/registered_PL_pixels_um.csv", np.c_[px, py, y], delimiter=",",
           header="x_um,y_um,PL_counts", comments="")
print("exported outputs/: registered PL, topography, PL mean and sd on 64x128 AFM grid")
