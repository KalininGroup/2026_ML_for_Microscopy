import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
OUT = "figures/fig1_findings.png"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
f1 = json.load(open("results/f1_noise_free.json"))
f2 = json.load(open("results/f2_ronchigram.json"))
f3 = json.load(open("results/f3_calibration_leak.json"))
f4 = json.load(open("results/f4_ctf_fit.json"))

fig, axs = plt.subplots(1, 4, figsize=(12, 2.9))
# --- F1: recorded noise against Poisson ---
doses = [10, 100, 1000, 10000]
obs = [f1["real_tem_dose%d" % d]["var_diff_over_2"] for d in doses]
m = f1["real_tem_dose10"]["mean"]
pix_A2 = (20 * 10 / 224) ** 2
exp_ = [m * m / (d * pix_A2) for d in doses]          # var of mean-normalised Poisson counts
axs[0].loglog(doses, exp_, "o-", color="#8a8a8a", label="Poisson shot noise expected")
axs[0].loglog(doses, np.array(obs) + 1e-12, "s", color="#c0392b", label="recorded (0 at every dose)")
axs[0].set_xlabel("dose (e/A^2)")
axs[0].set_ylabel("pixel variance")
axs[0].set_title("F1 recorded images carry no shot noise")
axs[0].legend(frameon=False, fontsize=6.5)
# --- F2: Ronchigram vs specimen, stage, thickness ---
keys = [k for k in f2]
axs[1].barh(range(len(keys)), [f2[k] for k in keys],
            color=["#c0392b" if "control" not in k else "#2a6fdb" for k in keys])
axs[1].set_yticks(range(len(keys)))
axs[1].set_yticklabels(keys, fontsize=6.5)
axs[1].invert_yaxis()
axs[1].set_xlabel("correlation with the Au Ronchigram")
axs[1].set_title("F2 Ronchigram ignores the specimen")
# --- F3: secret profile vs reported calibration ---
sec = f3["secret_profile"]
rep = [f3["tem_calibration"]["pixel_A"] / f3["nominal_tem_pixel_A"],
       f3["diff_calibration"]["camera_length_mm_true"] / 1000, f3["diff_calibration"]["ellipticity"] * 10,
       f3["diff_calibration"]["ellipticity_axis_deg"] / 30]
sv = [sec["magCal"], sec["camLCal"], sec["ellip"] * 10, sec["ellipAng"] / 30]
x = np.arange(4)
axs[2].bar(x - 0.18, sv, 0.34, color="#8a8a8a", label="hidden profile")
axs[2].bar(x + 0.18, rep, 0.34, color="#c0392b", label="reported to Sealed acquire()")
axs[2].set_xticks(x)
axs[2].set_xticklabels(["magCal", "camLCal", "ellip x10", "axis /30 deg"], fontsize=6.5)
axs[2].legend(frameon=False, fontsize=6.5, loc="upper left")
axs[2].set_ylim(0, 1.6)
axs[2].set_title("F3 hidden calibration is reported")
# --- F4: CTF fit error vs true defocus ---
for lab_, col in (("noise-free", "#2a6fdb"), ("200 e/px", "#e07b28")):
    r = [c for c in f4["cases"] if c["data"] == lab_]
    axs[3].scatter([c["true_df"] for c in r], [c["fit_df"] - c["true_df"] for c in r], s=8, color=col, label=lab_)
axs[3].axhline(0, color="#333333", lw=0.6)
axs[3].set_ylim(-30, 30)
axs[3].set_xlabel("true defocus (nm)")
axs[3].set_ylabel("fit_ctf_image error (nm)")
axs[3].set_title("F4 CTF fit bias -1.1 nm")
axs[3].legend(frameon=False, fontsize=6.5)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("saved", OUT)
