"""Landscape (~1.6:1) variants of the figures, for the slide deck.
Same numbers, same source files; only the layout differs."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formula_db import RES
from skeleton import hex_lattice_core, render_df

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, os.pardir, "figures")
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TXT, SUB, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": SUB,
                     "axes.labelcolor": TXT, "text.color": TXT,
                     "xtick.color": SUB, "ytick.color": SUB,
                     "axes.spines.top": False, "axes.spines.right": False})
ctrl = json.load(open(os.path.join(RES, "02_controls.json")))
stab = json.load(open(os.path.join(RES, "04_stability_and_assign.json")))
truth = {p["plant"]: p for p in ctrl["plants"] if "extracted" in p}

# deck fig1: 3 x 2 grid of plants
PL = [("benzene", [(0, 0)]), ("naphthalene", [(0, 0), (1, 0)]),
      ("anthracene", [(0, 0), (1, 0), (2, 0)]),
      ("pyrene", [(0, 0), (1, 0), (0, 1), (1, 1)]),
      ("coronene", [(0, 0), (1, 0), (-1, 0), (0, 1), (-1, 1), (0, -1), (1, -1)]),
      ("methylpyrene", [(0, 0), (1, 0), (0, 1), (1, 1)])]
fig, ax = plt.subplots(2, 3, figsize=(9.6, 6.0))
for a, (nm, ri) in zip(ax.ravel(), PL):
    sg = [(0, (1.0, -0.4), 1)] if nm.startswith("methyl") else []
    at, bo = hex_lattice_core(ri)
    a.imshow(render_df(at, bo, side_groups=sg, px_per_A=8.0, noise=0.02, seed=1),
             cmap="afmhot", origin="lower")
    a.axis("off")
    t = truth[nm]
    a.set_title("%s\nrings %d/%d   core C %d/%d" %
                (nm, t["extracted"]["rings"], t["true_rings"],
                 t["extracted"]["n_core"], t["true_C_ring_core"]), fontsize=10)
fig.suptitle("Simulated $\\Delta f$ maps: extracted / true", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "deck1_planted_truth.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# deck fig2: one real map + the sweep
fig, ax = plt.subplots(1, 2, figsize=(10.0, 5.6))
ax[0].imshow(np.asarray(Image.open(os.path.join(
    HERE, os.pardir, "data/afm/M3/Cu111-Ar5x-699-Xp-McBSP-FreqXLogr8.png")
).convert("L")), cmap="gray")
ax[0].axis("off")
ax[0].set_title("M3, measured $\\Delta f$ (authors' export)", fontsize=11)
a = ax[1]
sw = stab["threshold_sweep"]
reals = [r for m in stab["real"] for r in stab["real"][m]["frames"]]
for r in reals[:70]:
    a.plot(sw, [c if c is not None else np.nan for c in r["sweep"]],
           "-", color=C2, lw=0.8, alpha=0.30, zorder=2)
a.plot(sw, [c if c is not None else np.nan for c in stab["noise_only_frame"]["sweep"]],
       "-s", color="#191919", lw=2.6, ms=7, zorder=5)
for p_ in stab["plants_through_real_preprocessing"]:
    a.plot(sw, [c if c is not None else np.nan for c in p_["sweep"]],
           "-^", color=C1, lw=1.8, ms=6, alpha=0.85, zorder=4)
for p_ in stab["plants_under_stability_gate"]:
    a.plot(sw, [c if c is not None else np.nan for c in p_["sweep"]],
           "-o", color=C3, lw=2.4, ms=6, alpha=0.9, zorder=3)
a.plot([], [], "-o", color=C3, lw=2.4, ms=6, label="plants, clean: exact")
a.plot([], [], "-^", color=C1, lw=1.8, ms=6, label="plants + our preprocessing")
a.plot([], [], "-s", color="#191919", lw=2.6, ms=7, label="empty substrate")
a.plot([], [], "-", color=C2, lw=2.4, label="measured frames (n=160)")
a.set_yscale("symlog", linthresh=10)
a.set_xlabel("binarisation threshold")
a.set_ylabel("rings extracted")
a.grid(axis="y", color=GRID, lw=0.7); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=9, loc="upper left")
a.set_title("An empty frame yields up to %d rings"
            % stab["noise_only_frame"]["max_rings"], fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "deck2_transfer_failure.png"), dpi=150, bbox_inches="tight")
plt.close(fig)

# deck fig3: single cascade, M5
fig, a = plt.subplots(figsize=(10.0, 6.0))
st = stab["constrained_assignment"]["M5"]["shortlists"]["posESI_all"]["example_stages_last_h"]
vals = [s[1] for s in st[:-1]]
short = ["measured list", "no metal adduct", "Kind & Fiehn ratios",
         "closed-shell neutral", "C from imaged core", "heavy atoms bounded",
         "DBE $\\geq$ ring bound"][:len(vals)]
y = np.arange(len(vals))[::-1]
a.barh(y, vals, color=[C1] * 4 + [C2] * (len(vals) - 4), height=0.6)
for yy, v in zip(y, vals):
    a.text(v * 1.14, yy, "{:,}".format(v), va="center", fontsize=11, color=TXT)
a.set_yticks(y); a.set_yticklabels(short, fontsize=11)
a.set_xscale("log"); a.set_xlim(30, 3e5)
a.grid(axis="x", color=GRID, lw=0.7); a.set_axisbelow(True)
a.set_xlabel("formulas surviving (log scale)")
cas5 = stab["constrained_assignment"]["M5"]
sl5 = cas5["shortlists"]["posESI_all"]
a.set_title("M5: %s measured formulas $\\rightarrow$ %d at h=%d\n"
            "union over the read range h=%d-%d: %d  (%.0f$\\times$)"
            % ("{:,}".format(sl5["n_measured"]), vals[-1],
               cas5["annotation"]["rmax"], cas5["annotation"]["rmin"],
               cas5["annotation"]["rmax"], sl5["n_final"],
               sl5["reduction_factor"]), fontsize=12)
a.text(0.0, -0.17, "blue: chemistry only (no image).    orange: added by the image.",
       transform=a.transAxes, fontsize=10, color=SUB)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "deck3_cascade.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
for f in ["deck1_planted_truth.png", "deck2_transfer_failure.png", "deck3_cascade.png"]:
    im = Image.open(os.path.join(FIG, f))
    print(f, im.size, "aspect %.2f" % (im.size[0] / im.size[1]))
