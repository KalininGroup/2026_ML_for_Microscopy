# Figures: mystery-A data against the fitted twin, the synthetic benchmark, and the Cc-dE degeneracy.
import json
import os
import numpy as np
import matplotlib
import temview_kit as tk
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- settings ---
KIT = "/home/claude/next/TEM-view-hackathon-2026"
MYSTERY = KIT + "/challenges/01-twin-vs-reality/data/mystery-A"
RES = "results"
FIG = "figures"
DPI = 150
INK = "#222222"
MUTED = "#8a8a8a"
BLUE = "#2a6fdb"
ORANGE = "#e07b28"
FIELDS = ["CsUnc", "Cc", "dE", "convTEM", "magCal", "camLCal", "ellip", "ellipAng",
          "sourceSize", "scanAspect", "scanShear"]

os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK})
info = json.load(open(MYSTERY + "/README.json"))
tem_info = info["files"]["tem_focal_series.npz"]
stem_info = info["files"]["stem_haadf_sto.npz"]
fit = json.load(open(RES + "/mystery-A/mystery-A.profile.json"))
rep = json.load(open(RES + "/mystery-A/fit_report.json"))
default = json.load(open("default_profile.json"))

z = np.load(MYSTERY + "/tem_focal_series.npz")
tem_data = z["images"].astype(float)
diff_data = np.load(MYSTERY + "/diffraction_au.npz")["pattern"].astype(float)
stem_data = np.load(MYSTERY + "/stem_haadf_sto.npz")["image"].astype(float)

# --- simulate the same acquisitions with the default and with the fitted instrument ---
tem = tk.connect()
sims = {}
for label, prof in (("default", default), ("fitted", fit)):
    p = dict(prof)
    if label == "fitted":
        # the twin as fitted: Cc at the reference dE, which gives the measured focal spread
        p["Cc"] = rep["stages"]["tem"]["values"]["CcRef"]
        p["dE"] = 0.75
    tem.set_profile(p)
    df0 = rep["df0_nm"] if label == "fitted" else 0.0
    imgs = []
    for df in z["defocus_nm_nominal"]:
        tem.set(mode="tem", specimen="au", kV=200, corrector=False,
                fov_nm=tem_info["fov_nm_nominal"], dose=tem_info["dose_e_per_A2"],
                defocus_nm=float(df) + df0)
        a = tem.acquire().arrays["image"].astype(float)
        imgs.append(200 * a / a.mean())
    tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000)
    a = tem.acquire().arrays["pattern"].astype(float)
    dif = 200 * a / a.mean()
    tem.set(mode="stem", specimen="sto", kV=200, corrector=True,
            convergence_mrad=stem_info["convergence_mrad"],
            fov_nm=stem_info["fov_nm_nominal"], detector="haadf")
    a = tem.acquire().arrays["image"].astype(float)
    sims[label] = {"tem": np.array(imgs), "diff": dif, "stem": 200 * a / a.mean()}

# --- figure 1: data, fitted twin, and residuals for the three acquisitions ---
fig, ax = plt.subplots(3, 3, figsize=(9, 9))
panels = [("TEM, -150 nm", tem_data[0], sims["fitted"]["tem"][0], sims["default"]["tem"][0]),
          ("Diffraction (log, centre)", diff_data[64:192, 64:192],
           sims["fitted"]["diff"][64:192, 64:192], sims["default"]["diff"][64:192, 64:192]),
          ("HAADF-STEM SrTiO3", stem_data, sims["fitted"]["stem"], sims["default"]["stem"])]
for r, (title, d, f, dft) in enumerate(panels):
    show_d = np.log1p(d) if r == 1 else d
    show_f = np.log1p(f) if r == 1 else f
    lo, hi = np.percentile(show_d, [0.5, 99.5])
    ax[r, 0].imshow(show_d, cmap="gray", vmin=lo, vmax=hi)
    ax[r, 1].imshow(show_f, cmap="gray", vmin=lo, vmax=hi)
    res = (d - f) / np.sqrt(np.maximum(f, 1))
    ax[r, 2].imshow(res, cmap="RdBu_r", vmin=-4, vmax=4)
    # correlations on the displayed scale (log for diffraction, where the direct beam dominates)
    c_fit = np.corrcoef(show_d.ravel(), show_f.ravel())[0, 1]
    show_def = np.log1p(dft) if r == 1 else dft
    c_def = np.corrcoef(show_d.ravel(), show_def.ravel())[0, 1]
    ax[r, 0].set_title(title + ": data", fontsize=9)
    ax[r, 1].set_title("fitted twin (r = %.3f; default %.3f)" % (c_fit, c_def), fontsize=9)
    ax[r, 2].set_title("residual (data-twin)/sqrt(twin), sd %.2f" % res.std(), fontsize=9)
    for c in range(3):
        ax[r, c].axis("off")
fig.tight_layout()
fig.savefig(FIG + "/fig1_mystery_fit.png", dpi=DPI)
plt.close(fig)

# --- figure 2: radially averaged power spectra of the focal series ---
fig, ax = plt.subplots(1, 5, figsize=(13, 2.8), sharey=True)
pix = tem_info["pixel_A_nominal"]
for i in range(5):
    curves = []
    for arr in (tem_data[i], sims["fitted"]["tem"][i], sims["default"]["tem"][i]):
        a = arr - arr.mean()
        win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        f = np.abs(np.fft.fftshift(np.fft.fft2(a * win))) ** 2
        yy, xx = np.indices(f.shape)
        rr = np.hypot(yy - f.shape[0] // 2, xx - f.shape[1] // 2).astype(int)
        p = np.bincount(rr.ravel(), f.ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
        curves.append(np.log10(p[3:112]))
    k = np.arange(3, 112) / (f.shape[0] * pix)
    ax[i].plot(k, curves[2], color=MUTED, lw=1, label="default twin")
    ax[i].plot(k, curves[0], color=INK, lw=1.2, label="data")
    ax[i].plot(k, curves[1], color=BLUE, lw=1, ls="--", label="fitted twin")
    ax[i].set_title("defocus %d nm" % z["defocus_nm_nominal"][i], fontsize=9)
    ax[i].set_xlabel("spatial frequency (1/Å)")
ax[0].set_ylabel("log10 power")
ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG + "/fig2_thon_rings.png", dpi=DPI)
plt.close(fig)

# --- figure 3: synthetic benchmark, score per parameter ---
summ = json.load(open(RES + "/summary.json"))
ours = [summ["per_parameter_mean"][k] for k in FIELDS]
fig, ax = plt.subplots(figsize=(8, 3))
xs = np.arange(len(FIELDS))
ax.bar(xs, ours, color=BLUE, width=0.6)
for i, v in enumerate(ours):
    ax.text(xs[i], v + 1.5, "%.0f" % v, ha="center", fontsize=8, color=INK)
ax.set_xticks(xs)
ax.set_xticklabels(FIELDS, rotation=30, ha="right")
ax.set_ylim(0, 108)
ax.set_ylabel("mean score (0-100)")
ax.set_title("%d synthetic instruments with known answers: mean total %.1f (default instrument %.1f)"
             % (summ["n"], summ["ours_mean"], summ["default_mean"]), fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG + "/fig3_benchmark.png", dpi=DPI)
plt.close(fig)

# --- figure 4: Cc and dE are one number in these data (the focal spread) ---
E = 200e3
rel = (1 + 200 / 511) / (1 + 200 / 1022)
D_hat = rep["uncertainty_1sd"]["focal_spread_A_value"]
de = np.linspace(0.3, 1.2, 200)
cc_line = D_hat / (1e7 * rel * np.sqrt((de / 2.355 / E) ** 2 + default["dVV"] ** 2
                                       + 4 * default["dII"] ** 2))
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.add_patch(plt.Rectangle((0.3, 1.0), 0.9, 2.0, fill=False, ec=MUTED, ls=":"))
ok = (cc_line >= 1.0) & (cc_line <= 3.0)
ax.plot(de[ok], cc_line[ok], color=BLUE, lw=2, label="same focal spread %.0f Å" % D_hat)
ax.plot([fit["dE"]], [fit["Cc"]], "o", color=ORANGE, label="submitted (best expected score)")
cons = json.load(open(RES + "/mystery-A/mystery-A.consistent.profile.json"))
ax.plot([cons["dE"]], [cons["Cc"]], "s", color=BLUE, ms=6, label="consistent profile (working twin)")
ax.set_xlabel("energy spread dE (eV)")
ax.set_ylabel("Cc (mm)")
ax.set_xlim(0.25, 1.25)
ax.set_ylim(0.9, 3.1)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.set_title("mystery-A: only the focal spread is measured", fontsize=9)
fig.tight_layout()
fig.savefig(FIG + "/fig4_cc_de.png", dpi=DPI)
plt.close(fig)
print("figures written to", FIG)
