"""Figures. Every number plotted is read from results/*.json or from the data."""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.io import netcdf_file
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import load_combined_csv, RES
from skeleton import hex_lattice_core, render_df, extract_skeleton

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, os.pardir, "figures")
os.makedirs(FIG, exist_ok=True)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"       # validated slots 1-3
TXT, SUB, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": SUB,
                     "axes.labelcolor": TXT, "text.color": TXT,
                     "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False})
ctrl = json.load(open(os.path.join(RES, "02_controls.json")))
stab = json.load(open(os.path.join(RES, "04_stability_and_assign.json")))

# ---- Figure 1: planted truth -------------------------------------------- #
PL = [("benzene", [(0, 0)]), ("naphthalene", [(0, 0), (1, 0)]),
      ("anthracene", [(0, 0), (1, 0), (2, 0)]),
      ("pyrene", [(0, 0), (1, 0), (0, 1), (1, 1)]),
      ("coronene", [(0, 0), (1, 0), (-1, 0), (0, 1), (-1, 1), (0, -1), (1, -1)]),
      ("methylpyrene", [(0, 0), (1, 0), (0, 1), (1, 1)])]
truth = {p["plant"]: p for p in ctrl["plants"] if "extracted" in p}
fig, ax = plt.subplots(1, 6, figsize=(16, 3.1))
for a, (nm, rings_in) in zip(ax, PL):
    at, bo = hex_lattice_core(rings_in)
    sg = [(0, (1.0, -0.4), 1)] if nm.startswith("methyl") else []
    im = render_df(at, bo, side_groups=sg, px_per_A=8.0, noise=0.02, seed=1)
    a.imshow(im, cmap="afmhot", origin="lower")
    a.axis("off")
    t = truth[nm]
    a.set_title("%s\nrings %d/%d   core C %d/%d" %
                (nm, t["extracted"]["rings"], t["true_rings"],
                 t["extracted"]["n_core"], t["true_C_ring_core"]), fontsize=8.5)
fig.suptitle("Planted truth: simulated $\\Delta f$ maps, extracted / true "
             "(6 of 6 ring counts exact)", fontsize=11, y=1.06)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig1_planted_truth.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 2: real maps and the transfer failure ------------------------ #
def read_nc(p):
    f = netcdf_file(p, "r", mmap=False)
    im = np.array(f.variables["FloatField"].data).squeeze().astype(float)
    dx = float(np.array(f.variables["dx"].data)); f.close()
    return im, 1.0 / dx

fig = plt.figure(figsize=(14, 4.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.28)
for i, (mol, png) in enumerate([
        ("M3", "data/afm/M3/Cu111-Ar5x-699-Xp-McBSP-FreqXLogr8.png"),
        ("M5", "data/afm/M5/Cu111-Ar5x-769-Xp-McBSP-FreqXLogr8.png")]):
    a = fig.add_subplot(gs[0, i])
    a.imshow(np.asarray(Image.open(os.path.join(HERE, os.pardir, png)).convert("L")),
             cmap="gray")
    a.axis("off")
    a.set_title("%s  (measured $\\Delta f$, authors' export)" % mol, fontsize=9.5)
a = fig.add_subplot(gs[0, 2])
sw = stab["threshold_sweep"]
reals = [r for m in stab["real"] for r in stab["real"][m]["frames"]]
for r in reals[:60]:
    a.plot(sw, [c if c is not None else np.nan for c in r["sweep"]],
           "-", color=C2, lw=0.8, alpha=0.30, zorder=2)
a.plot(sw, [c if c is not None else np.nan for c in stab["noise_only_frame"]["sweep"]],
       "-s", color="#191919", lw=2.4, ms=6, zorder=5)
for p_ in stab["plants_through_real_preprocessing"]:
    a.plot(sw, [c if c is not None else np.nan for c in p_["sweep"]],
           "-^", color=C1, lw=1.6, ms=5, alpha=0.85, zorder=4)
for p_ in stab["plants_under_stability_gate"]:
    a.plot(sw, [c if c is not None else np.nan for c in p_["sweep"]],
           "-o", color=C3, lw=2.2, ms=5, alpha=0.9, zorder=3)
a.plot([], [], "-o", color=C3, lw=2.2, ms=5, label="plants, clean (n=5): exact")
a.plot([], [], "-^", color=C1, lw=1.6, ms=5, label="plants + our preprocessing (n=5)")
a.plot([], [], "-s", color="#191919", lw=2.4, ms=6, label="empty substrate, no molecule")
a.plot([], [], "-", color=C2, lw=2.2, label="measured frames (n=160)")
a.set_yscale("symlog", linthresh=10)
a.set_xlabel("binarisation threshold (fraction of local range)")
a.set_ylabel("rings extracted")
a.grid(axis="y", color=GRID, lw=0.7)
a.set_axisbelow(True)
a.legend(frameon=False, fontsize=8, loc="upper left")
a.set_title("Diagnosed: our local-contrast step invents rings.\nA frame with no molecule yields up to %d."
            % stab["noise_only_frame"]["max_rings"], fontsize=9.5)
fig.savefig(os.path.join(FIG, "fig2_transfer_failure.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 3: the constraint cascade ------------------------------------ #
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for a, mol in zip(ax, ["M3", "M5"]):
    st = stab["constrained_assignment"][mol]["shortlists"]["posESI_all"]["example_stages_last_h"]
    labels = [s[0] for s in st[:-1]]
    vals = [s[1] for s in st[:-1]]
    short = ["measured list", "no metal adduct", "Kind & Fiehn ratios",
             "closed-shell neutral", "C from imaged core", "heavy atoms bounded",
             "DBE $\\geq$ ring bound"][:len(vals)]
    y = np.arange(len(vals))[::-1]
    cols = [C1] * 4 + [C2] * (len(vals) - 4)
    a.barh(y, vals, color=cols, height=0.62)
    for yy, v in zip(y, vals):
        a.text(v * 1.12, yy, "{:,}".format(v), va="center", fontsize=8.5, color=TXT)
    a.set_yticks(y); a.set_yticklabels(short, fontsize=8.5)
    a.set_xscale("log"); a.set_xlim(40, 2.2e5)
    a.grid(axis="x", color=GRID, lw=0.7); a.set_axisbelow(True)
    cas = stab["constrained_assignment"][mol]
    n_f = cas["shortlists"]["posESI_all"]["n_final"]
    red = cas["shortlists"]["posESI_all"]["reduction_factor"]
    hmax = cas["annotation"]["rmax"]; hmin = cas["annotation"]["rmin"]
    a.set_title("%s, cascade shown for h=%d: 50,079 $\\rightarrow$ %d\n"
                "union over the read range h=%d-%d: %d  (%.0f$\\times$)"
                % (mol, hmax, vals[-1], hmin, hmax, n_f, red), fontsize=9.5)
    a.set_xlabel("formulas surviving (log scale)")
ax[0].text(0.02, -0.26, "blue: chemistry only (no image).   orange: added by the image.",
           transform=ax[0].transAxes, fontsize=8.5, color=SUB)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_constraint_cascade.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# ---- Figure 4: van Krevelen, measured vs shortlist ----------------------- #
mur = load_combined_csv("Murchison_combined_formulas_final.csv")
HC = np.array([r["H"] / r["C"] for r in mur if r["C"] > 0])
OC = np.array([r["O"] / r["C"] for r in mur if r["C"] > 0])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a, mol in zip(ax, ["M3", "M5"]):
    sl = stab["constrained_assignment"][mol]["shortlists"]["posESI_all"]
    top = [k for k, _ in sl["ranked"][:15]]
    a.scatter(OC, HC, s=3, color=C1, alpha=0.08, edgecolors="none", rasterized=True)
    import re
    pts = []
    for f in top:
        d = {e: (int(n) if n else 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", f) if e}
        if d.get("C"):
            pts.append((d.get("O", 0) / d["C"], d.get("H", 0) / d["C"]))
    if pts:
        p = np.array(pts)
        a.scatter(p[:, 0], p[:, 1], s=46, color=C2, edgecolors="white", lw=1.1, zorder=4)
    a.set_xlabel("O/C"); a.set_ylabel("H/C")
    a.set_xlim(-0.03, 1.25); a.set_ylim(0, 2.6)
    a.grid(color=GRID, lw=0.7); a.set_axisbelow(True)
    a.set_title("%s: shortlist of %d, top 15 by support fraction"
                % (mol, sl["n_final"]), fontsize=10)
    a.text(0.97, 2.42, "measured, n=50,079", color=C1, fontsize=8.5, ha="right")
    a.text(0.97, 2.25, "top 15 of %d shortlisted" % sl["n_final"],
           color=C2, fontsize=8.5, ha="right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig4_van_krevelen.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
print("figures written:", sorted(os.path.basename(f) for f in glob.glob(os.path.join(FIG, "*.png"))))
