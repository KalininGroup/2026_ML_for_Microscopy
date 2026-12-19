import json
import numpy as np
from scipy import ndimage, stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
D = "data/"
R = "results/"
FIG = "fig/f10_transients_vs_pl.png"
NAMES = ["trefm_depth_hz", "trefm_tau_slow_us", "trefm_beta_slow", "trefm_resid_shift_hz"]
LABELS = ["dip depth (Hz)", "tau_slow (us)", "beta_slow", "residual shift (Hz)"]
SITE_R = 1   # half-width (AFM pixels) of the window averaged at each TRPL site

# --- load ---
fw = np.load(R + "forward.npz")
F = fw["F"]
y = fw["pl_obs"]
topo_f = fw["topo_f"]
tr = np.load(R + "trefm_transient_maps.npz")
trpl = json.load(open(R + "trpl.json"))["rows"]
summ = json.load(open(R + "model_summary.json"))
ny, nx = topo_f.shape

# --- 1) each transient map pushed through F vs measured PL (same resolution) ---
pl_corr = {}
proj = {}
for nm in NAMES:
    v = tr[nm].ravel()
    if nm == "trefm_tau_slow_us":
        v = np.log(v)
    p = F @ v
    proj[nm] = p
    r, pval = stats.pearsonr(p, y)
    pl_corr[nm] = {"r": float(r), "p": float(pval)}
    print("PL vs F[%s]: r = %.2f" % (nm, r))
# partial correlation with height removed (is it more than topography?)
pt = F @ topo_f.ravel()
for nm in NAMES:
    rp = stats.pearsonr(y - np.polyval(np.polyfit(pt, y, 1), pt),
                        proj[nm] - np.polyval(np.polyfit(pt, proj[nm], 1), pt))[0]
    pl_corr[nm]["r_partial_height"] = float(rp)
    print("   partial r given height: %.2f" % rp)

# --- 2) transient parameters on ridges vs troughs (height terciles) ---
h = ndimage.gaussian_filter(topo_f, 1.0)
lo, hi = np.percentile(h, [33, 67])
ridge = h > hi
trough = h < lo
morph = {}
for nm in NAMES:
    v = tr[nm]
    d = float(v[ridge].mean() - v[trough].mean())
    se = float(np.sqrt(v[ridge].var() / ridge.sum() + v[trough].var() / trough.sum()))
    morph[nm] = {"ridge": float(v[ridge].mean()), "trough": float(v[trough].mean()),
                 "diff": d, "diff_over_sd": d / float(v.std())}
    print("%-22s ridge %.3f trough %.3f  diff = %.2f sd" % (nm, v[ridge].mean(),
                                                         v[trough].mean(), d / v.std()))

# --- 3) TRPL sites: local transient parameters vs TRPL lifetime ---
sites = []
for row in trpl:
    ix = min(int(row["x_um"] / 20.0 * nx), nx - 1)
    iy = min(int(row["y_um"] / 10.0 * ny), ny - 1)
    win = (slice(max(iy - SITE_R, 0), iy + SITE_R + 1), slice(max(ix - SITE_R, 0), ix + SITE_R + 1))
    rec = {"trace": row["trace"], "tau_avg_ns": row["tau_avg_ns"]}
    for nm in NAMES:
        rec[nm] = float(tr[nm][win].mean())
    sites.append(rec)
tpl = np.array([s["tau_avg_ns"] for s in sites])
site_corr = {}
for nm in NAMES:
    v = np.array([s[nm] for s in sites])
    rho = stats.spearmanr(v, tpl)[0]
    site_corr[nm] = float(rho)
    print("TRPL <tau> vs %s at 6 sites: Spearman %.2f" % (nm, rho))

json.dump({"pl_corr": pl_corr, "ridge_vs_trough": morph, "trpl_sites": sites,
           "trpl_spearman": site_corr,
           "cv_M3": summ["M3_all_features_GP"]["cv"], "cv_M4": summ["M4_M3_plus_transients_GP"]["cv"],
           "cv_M5": summ["M5_transients_only_GP"]["cv"]},
          open(R + "transients_vs_pl.json", "w"), indent=1)

# --- figure ---
fig, axs = plt.subplots(1, 4, figsize=(20, 4.2))
for a, nm, lab in zip(axs, NAMES, LABELS):
    a.scatter(proj[nm] if nm != "trefm_tau_slow_us" else np.exp(proj[nm]), y, s=6, alpha=0.4)
    a.set_xlabel(lab + ", blurred to PL resolution")
    a.set_ylabel("measured PL (counts)")
    a.set_title("r = %.2f (partial | height: %.2f)" % (pl_corr[nm]["r"],
                                                     pl_corr[nm]["r_partial_height"]))
fig.tight_layout()
fig.savefig(FIG, dpi=85)
print("saved", FIG)
