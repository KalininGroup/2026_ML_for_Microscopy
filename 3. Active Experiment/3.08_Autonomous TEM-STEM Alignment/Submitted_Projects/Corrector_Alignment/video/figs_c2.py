# figures for the c2 video: assets/fig_cliff.png (aligned of 12 vs source size, Ronchigram loop vs scan
# pipeline) and assets/fig_parallax.png (the two image panels of align/results/fig_wz_parallax.png).
# counts: Ronchigram loop from exp26, scan pipeline from exp39b (1-5 A) and exp39 (10 A)
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
A = Path(__file__).resolve().parent / "assets"
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#dddddd"
plt.rcParams.update({"font.size": 15, "font.family": "Calibri", "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.plot([0, 0.5, 1, 2, 5], [12, 10, 1, 0, 0], "-o", color=ORANGE, lw=2.5, ms=9, label="Ronchigram loop")
ax.plot([1, 2, 5, 10], [12, 12, 11, 0], "-o", color=BLUE, lw=2.5, ms=9, label="4D scan pipeline (ours)")
ax.set_xscale("symlog", linthresh=0.5); ax.set_xticks([0, 0.5, 1, 2, 5, 10]); ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10"])
ax.set_xlabel("source size, sd (Å)"); ax.set_ylabel("films aligned, of 12"); ax.set_ylim(-0.5, 13.5)
ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", fontsize=13)
ax.set_title("5 counts/px, full loop from raw draws", fontsize=15, color=INK)
fig.savefig(A / "fig_cliff.png", dpi=150, bbox_inches="tight"); plt.close(fig)

im = Image.open(ROOT / "align/results/fig_wz_parallax.png")
im.crop((0, 0, 1270, im.height)).save(A / "fig_parallax.png")

# exp41 (blur, distortion) and exp41b (drift, all, +cal): aligned of 12
arms = ["none", "blur", "3% distortion", "drift", "all three"]
raw, cal = [12, 12, 12, 2, 5], [12, None, 12, 12, 12]
fig, ax = plt.subplots(figsize=(6.4, 5.2))
x = range(len(arms))
ax.bar([i - 0.2 for i in x], raw, 0.38, color=ORANGE, label="uncalibrated")
ax.bar([i + 0.2 for i in x], [c or 0 for c in cal], 0.38, color=BLUE, label="+ defocus-ruler scan")
ax.set_xticks(list(x)); ax.set_xticklabels(arms, fontsize=13); ax.set_ylabel("films aligned, of 12")
ax.set_ylim(0, 15); ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=13)
ax.set_title("Real-scan imperfections", fontsize=15, color=INK)
fig.savefig(A / "fig_scanfix.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("ok")
