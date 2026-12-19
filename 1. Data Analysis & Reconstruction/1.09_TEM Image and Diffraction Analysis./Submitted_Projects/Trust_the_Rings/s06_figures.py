import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- settings ---
OUT = "figures"
TRUTH = "synthetic/TRUTH.csv"
CASES = "synthetic/cases.csv"
METHODS = {"reference": "results/reference_synthetic.csv",
           "my fitter": "results/ctf_synthetic.csv",
           "hybrid + debias (CV)": "results/ctf_synthetic_calibrated_cv.csv"}
COLORS = {"reference": "#8a8a8a", "my fitter": "#2a6fdb", "hybrid + debias (CV)": "#e07b28"}
SPEC_COL = {"au": "#c9a227", "si": "#2a6fdb", "sto": "#2e9d5b"}
NOMINAL = {"au": 4.078, "si": 5.431, "sto": 3.905}
DOSES = ["50", "200", "1000", "noise-free"]
INK = "#333333"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9a9a9a",
                     "axes.spines.top": False, "axes.spines.right": False})

# --- load truth ---
tru = {r["case"]: r for r in csv.DictReader(open(TRUTH))}
dose = {r["case"]: r["counts_per_px"] for r in csv.DictReader(open(CASES))}
ctf_cases = sorted(c for c in tru if c.startswith("ctf"))

# --- per-case CTF score, same formula as the scorer ---
scores = {}
errs = {}
for name, path in METHODS.items():
    P = {r["case"]: r for r in csv.DictReader(open(path))}
    sc = []
    er = []
    for c in ctf_cases:
        t = tru[c]
        p = P[c]
        e_df = float(p["defocus_nm"]) - float(t["defocus_nm"])
        e_a1 = float(p["astigmatism_nm"]) - float(t["astigmatism_nm"])
        e_ax = (float(p["astigmatism_deg"]) - float(t["astigmatism_deg"]) + 90) % 180 - 90
        frac = min(float(t["astigmatism_nm"]) / 3.0, 1.0)
        ax_f = (1 - frac) + frac * np.exp(-(e_ax / 10) ** 2)
        sc.append(100 * np.exp(-(e_df / 5) ** 2) * np.exp(-(e_a1 / 3) ** 2) * ax_f)
        er.append([float(t["defocus_nm"]), float(t["astigmatism_nm"]), e_df, e_a1])
    scores[name] = np.array(sc)
    errs[name] = np.array(er)

# --- figure 1: CTF score by dose ---
fig, ax = plt.subplots(figsize=(6.4, 3.0))
w = 0.26
for j, name in enumerate(METHODS):
    for i, d in enumerate(DOSES):
        sel = np.array([dose[c] == d for c in ctf_cases])
        ax.bar(i + (j - 1) * w, scores[name][sel].mean(), w * 0.92, color=COLORS[name],
               label=name if i == 0 else None)
ax.set_xticks(range(len(DOSES)))
ax.set_xticklabels([d + " e/px" if d != "noise-free" else d for d in DOSES])
ax.set_ylabel("mean CTF case score")
ax.set_ylim(0, 100)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(OUT + "/fig1_ctf_by_dose.png", dpi=200)

# --- figure 2: defocus and astigmatism error against the truth ---
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for name in ["reference", "my fitter"]:
    E = errs[name]
    axs[0].scatter(E[:, 0], E[:, 2], s=10, color=COLORS[name], label=name, alpha=0.85)
    axs[1].scatter(E[:, 1], E[:, 3], s=10, color=COLORS[name], alpha=0.85)
axs[0].axhline(0, color=INK, lw=0.6)
axs[1].axhline(0, color=INK, lw=0.6)
axs[0].set_ylim(-30, 30)
axs[1].set_ylim(-15, 25)
axs[0].set_xlabel("true defocus (nm)")
axs[0].set_ylabel("defocus error (nm)")
axs[1].set_xlabel("true astigmatism (nm)")
axs[1].set_ylabel("astigmatism error (nm)")
axs[0].legend(frameon=False, loc="lower left")
axs[0].text(0.02, 0.97, "points off the axis are clipped", transform=axs[0].transAxes,
            va="top", fontsize=7, color="#666666")
fig.tight_layout()
fig.savefig(OUT + "/fig2_ctf_errors.png", dpi=200)

# --- figure 3: diffraction lattice parameter, synthetic and challenge ---
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
sets = [("results/diff_synthetic.csv", "synthetic (truth = reference a)"),
        ("results/diff_challenge.csv", "challenge cases")]
for k, (path, title) in enumerate(sets):
    R = list(csv.DictReader(open(path)))
    for j, sp in enumerate(NOMINAL):
        v = np.array([float(r["a_measured_A"]) for r in R if r["specimen"] == sp])
        dev = (v - NOMINAL[sp]) / NOMINAL[sp] * 100
        x = j + np.linspace(-0.25, 0.25, len(v)) if len(v) > 1 else np.array([j])
        axs[k].scatter(x, dev, s=12, color=SPEC_COL[sp])
    axs[k].axhspan(-0.02 / 4.0 * 100, 0.02 / 4.0 * 100, color="#dddddd", zorder=0)
    axs[k].axhline(0, color=INK, lw=0.6)
    axs[k].set_xticks(range(3))
    axs[k].set_xticklabels(["Au", "Si", "SrTiO3"])
    axs[k].set_title(title, fontsize=9)
    axs[k].set_ylim(-1.2, 1.2)
axs[0].set_ylabel("measured a vs reference (%)")
axs[1].text(0.98, 0.03, "grey band: 0.02 A tolerance", transform=axs[1].transAxes,
            ha="right", fontsize=7, color="#666666")
fig.tight_layout()
fig.savefig(OUT + "/fig3_diffraction.png", dpi=200)
print("saved 3 figures in", OUT)
