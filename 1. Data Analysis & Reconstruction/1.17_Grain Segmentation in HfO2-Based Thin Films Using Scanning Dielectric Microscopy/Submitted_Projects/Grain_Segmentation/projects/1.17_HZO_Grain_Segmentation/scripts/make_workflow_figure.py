"""Workflow diagram for the 2-page summary (no data content)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
out = Path(__file__).resolve().parents[1] / "docs/final_submission/figures/fig0_workflow.png"
fig, ax = plt.subplots(figsize=(7.4, 1.19)); ax.set_xlim(0, 100); ax.set_ylim(2.3, 21.7); ax.axis("off")
boxes = [(1, "Physical data\nfloat32 × gain\nSDM + PFM · F/B"), (21, "Diagnostics\nlag · noise\nregistration"),
         (41, "Reconstruction\nR0–R5 (R2, R4\nNoise2Noise)"), (61, "Segmentation\nS0–S7 (classical,\nk-means, DINOv2,\nSAM 2.1, U-Net)"),
         (81, "Evaluation\nsynthetic truth ·\n3-fold CV ·\nbootstrap")]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 3), 17.5, 18, boxstyle="round,pad=0.4,rounding_size=1.5", fc="#eef3fa", ec="#2f6db5", lw=1))
    ax.text(x + 8.75, 12, t, ha="center", va="center", fontsize=8.4, fontweight="normal", linespacing=1.15, color="#1a1a1a")
for x in (19, 39, 59, 79):
    ax.annotate("", xy=(x + 2, 12), xytext=(x - 0.2, 12), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1))
fig.tight_layout(pad=0.1); fig.savefig(out, dpi=250, bbox_inches="tight", pad_inches=0.02); print(out)
