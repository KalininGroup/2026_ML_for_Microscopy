import json
import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

# --- settings ---
OUT = "figures/"
BR = "raw/FusionScope_Hackathon_Brass_Dataset_20261202/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/"
WI = "raw/FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths/Wire_Dataset/data/Superconducting_Wire/AFM_SEM_EDS/"
WIN = 144
INK = "#333333"
ACC = "#ffb347"
plt.rcParams.update({"font.size": 8})

# --- figure 1: brass ---
geo = json.load(open("results/brass_geometry.json"))
fb = json.load(open("results/brass_features.json"))
g = np.load("results/brass_features.npz")
se = tifffile.imread(BR + "SEM_BSD_AFM/sem_secondary_electron.tif")
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
axs[0].imshow(se, cmap="gray")
axs[0].set_title("SE (27.9 um field)")
axs[1].imshow(g["p_cu"], cmap="RdBu_r", vmin=0, vmax=1)
axs[1].set_title("P(Cu-rich), EDS K lines")
axs[2].imshow(g["hgt"] * 1e3, cmap="viridis", vmin=-60, vmax=40)
axs[2].contour(g["afm_cov"], levels=[0.5], colors="w", linewidths=0.8)
axs[2].set_title("relief (nm), AFM field outlined")
for r_ in fb["recommendations"]:
    cy, cx = r_["centre_px_rc"]
    for a in (axs[1], axs[2]):
        a.add_patch(Rectangle((cx - WIN / 2, cy - WIN / 2), WIN, WIN, fill=False, ec=ACC, lw=1.2))
        a.text(cx - WIN / 2, cy - WIN / 2 - 8, str(r_["rank"]), color=ACC, fontsize=8, weight="bold")
for a in axs[:3]:
    a.axis("off")
lab = ["relief vs AFM,\\nstored alignment", "relief vs AFM,\\nre-registered", "EDS counts vs relief,\\nstored placement",
       "EDS counts vs relief,\\nre-registered"]
lab = [l_.replace("\\n", "\n") for l_ in lab]
vals = [geo["height"]["r_saved_shape_from_shading_vs_afm_stored_alignment"], geo["height"]["r_saved_shape_from_shading_vs_afm"],
        fb["eds_registration"]["r_counts_vs_relief_supplied_placement"], fb["eds_registration"]["r_counts_vs_relief"]]
axs[3].barh(range(4), vals, color=["#bbbbbb", "#2a6fdb", "#bbbbbb", "#2a6fdb"])
axs[3].set_yticks(range(4))
axs[3].set_yticklabels(lab, fontsize=7)
axs[3].invert_yaxis()
axs[3].set_xlabel("correlation r")
axs[3].set_xlim(-0.3, 1.0)
for i, v in enumerate(vals):
    axs[3].text(max(v, 0) + 0.02, i, "%.2f" % v, va="center", fontsize=7)
axs[3].spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "fig1_brass.png", dpi=200)

# --- figure 2: polymer ---
pj = json.load(open("results/polymer.json"))
pz = np.load("results/polymer.npz")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 1, 0.9]})
axs[0].imshow(pz["comp"], cmap="gray", vmin=np.percentile(pz["comp"], 1), vmax=np.percentile(pz["comp"], 99))
axs[0].contour(pz["inside"], levels=[0.5], colors=ACC, linewidths=0.8)
cols = {0: "#2a6fdb", 1: "#e07b28", 2: "#2e9d5b"}
for y, x, r, c, s in pz["feats"]:
    axs[0].add_patch(Circle((x, y), r + 2, fill=False, ec=cols[int(c)], lw=0.7))
axs[0].set_title("BSD survey (40 um): dark, bright, relief")
axs[1].imshow(np.log(pz["stiff_g"]), cmap="magma")
axs[1].set_title("FIRE stiffness, re-registered onto BSD")
for a in axs[:2]:
    a.axis("off")
ks = ["dark", "relief", "bright"]
fr = [pj["bsd_class_vs_fire"][k]["compliant_fraction"] for k in ks]
nn = [pj["bsd_class_vs_fire"][k]["n_in_fire_field"] for k in ks]
axs[2].bar(range(3), fr, color=[cols[0], cols[2], cols[1]])
for i in range(3):
    axs[2].text(i, fr[i] + 0.02, "n=%d" % nn[i], ha="center", fontsize=7)
axs[2].set_xticks(range(3))
axs[2].set_xticklabels(["dark disk", "relief", "bright disk"])
axs[2].set_ylabel("fraction compliant (FIRE)")
axs[2].set_ylim(0, 1)
axs[2].spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "fig2_polymer.png", dpi=200)

# --- figure 3: wire ---
wj = json.load(open("results/wire.json"))
wz = np.load("results/wire.npz", allow_pickle=True)
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), gridspec_kw={"width_ratios": [1, 0.8, 1]})
axs[0].imshow(wz["lab"], cmap="viridis")
oy, ox = wj["afm_registration"]["afm20_origin_in_eds_px_rc"]
axs[0].add_patch(Rectangle((ox, oy), 333, 333, fill=False, ec="w", lw=1))
axs[0].set_title("60 um EDS phases; 20 um AFM field (box)")
axs[0].axis("off")
hb = wj["afm_height_by_phase_nm"]
ks = ["Nb-Sn filament core", "interface / Sn-bronze", "Cu matrix"]
axs[1].bar(range(3), [hb[k] for k in ks], color=["#2a6fdb", "#7a5195", "#e07b28"])
axs[1].axhline(0, color=INK, lw=0.6)
axs[1].set_xticks(range(3))
axs[1].set_xticklabels(["filament", "interface", "Cu"])
axs[1].set_ylabel("AFM height (nm, median)")
axs[1].spines[["top", "right"]].set_visible(False)
nb7 = tifffile.imread(WI + "eds_Nb_700um_1000px.tif").astype(float)
axs[2].imshow(np.nan_to_num(wz["nb7"]), cmap="gray")
pts = wz["pts"]
sc = axs[2].scatter(pts[:, 1], pts[:, 0], c=np.clip(wz["z"], -3, 3), cmap="RdBu", s=2)
for r_ in wj["overview_recommendations"][:5]:
    y, x = r_["centre_px_rc"]
    axs[2].add_patch(Circle((x, y), 14, fill=False, ec=ACC, lw=1.2))
axs[2].set_title("700 um: Sn/Nb z per subelement;\nrings: measure next")
axs[2].axis("off")
fig.tight_layout()
fig.savefig(OUT + "fig3_wire.png", dpi=200)
print("saved 3 figures")
