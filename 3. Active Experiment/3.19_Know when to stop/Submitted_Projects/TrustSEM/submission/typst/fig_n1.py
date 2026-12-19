"""Figure 2 (exploratory): N1 against the forest by voltage on 277 BSE images, and training mean, forest and N1 on 114 unseen tiles. Reads saved CSVs only."""
import csv, collections
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[2] / "benchmark/results"
L = lambda p: list(csv.DictReader(open(p)))
n1, b, t = L(R / "robustez_n1/filas.csv"), L(R / "robustez/filas.csv"), L(R / "campana_final/e2_b_vs_n1.csv")
INK, GREY, LIGHT, RUST = "#171717", "#737373", "#D4D4D4", "#A33D2D"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "axes.edgecolor": INK, "axes.linewidth": 0.6, "svg.fonttype": "none"})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.05), gridspec_kw={"width_ratios": [1.15, 1]})
kv = ["5", "10", "20"]
mb = [np.mean([float(r["error_pp"]) for r in b if r["voltage"] == k]) for k in kv]
mn = [np.mean([float(r["error_pp"]) for r in n1 if r["voltage"] == k]) for k in kv]
fb = [100 * np.mean([int(r["fallback"]) for r in n1 if r["voltage"] == k]) for k in kv]
x = np.arange(3); w = 0.36
ax[0].bar(x - w / 2, mb, w, color=LIGHT, edgecolor=INK, linewidth=0.5, label="Forest (trained on 2 specimens)")
ax[0].bar(x + w / 2, mn, w, color=RUST, edgecolor=INK, linewidth=0.5, label="N1 two-mode rule (no trained classifier)")
for i in range(3):
    ax[0].text(x[i] - w / 2, mb[i] + 0.3, f"{mb[i]:.1f}", ha="center", fontsize=6.3, color=INK)
    ax[0].text(x[i] + w / 2, mn[i] + 0.3, f"{mn[i]:.1f}", ha="center", fontsize=6.3, color=RUST)
    ax[0].text(x[i] + w / 2, 0.5, f"{fb[i]:.0f}% no\nmode", ha="center", fontsize=5.3, color="white" if mn[i] > 4 else INK)
ax[0].set_xticks(x); ax[0].set_xticklabels([k + " kV" for k in kv]); ax[0].set_ylabel("mean error of the fraction (pp)")
ax[0].set_ylim(0, 24); ax[0].set_title("a  277 BSE images of the same 12 fields", loc="left", fontsize=7.2, fontweight="bold")
ax[0].legend(frameon=False, fontsize=5.8, loc="upper right")
sp = ["AsCast", "Q980_0h_WC", "Q980_9h_AC"]; lab = ["AsCast", "Q980 0h", "Q980 9h"]
en = [np.mean([float(r["err_n1"]) for r in t if r["specimen"] == s]) for s in sp]
ec = [np.mean([float(r["err_const"]) for r in t if r["specimen"] == s]) for s in sp]
eb = [np.mean([float(r["err_b"]) for r in t if r["specimen"] == s]) for s in sp]
w2 = 0.26
ax[1].bar(x - w2, ec, w2, color="white", edgecolor=INK, linewidth=0.5, label="training mean")
ax[1].bar(x, eb, w2, color=LIGHT, edgecolor=INK, linewidth=0.5, label="Forest (delivered)")
ax[1].bar(x + w2, en, w2, color=RUST, edgecolor=INK, linewidth=0.5, label="N1")
for i in range(3):
    ax[1].text(x[i] - w2, ec[i] + 0.3, f"{ec[i]:.1f}", ha="center", fontsize=6.3, color=INK)
    ax[1].text(x[i], eb[i] + 0.3, f"{eb[i]:.1f}", ha="center", fontsize=6.3, color=INK)
    ax[1].text(x[i] + w2, (8.35 if 6.9 < en[i] < 8.2 else en[i] + 0.3), f"{en[i]:.1f}", ha="center", fontsize=6.3, color=RUST)  # keep the label clear of the 8 pp line
ax[1].axhline(8, color=GREY, lw=0.6, ls=(0, (3, 2))); ax[1].text(2.55, 8.3, "8 pp", fontsize=5.6, color=GREY, ha="right")
ax[1].set_xticks(x); ax[1].set_xticklabels(lab); ax[1].set_ylim(0, 24)
ax[1].set_title("b  114 tiles outside the central crop (11 fields)", loc="left", fontsize=7.2, fontweight="bold"); ax[1].legend(frameon=False, fontsize=5.8, loc="upper right", ncol=3, columnspacing=1.0, handlelength=1.4)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.tick_params(length=2, width=0.5)
fig.tight_layout(pad=0.5)
fig.savefig(Path(__file__).with_name("fig_n1.svg"), bbox_inches="tight", pad_inches=0.08); fig.savefig(Path(__file__).with_name("fig_n1.png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
print("ok", [round(v, 2) for v in mb], [round(v, 2) for v in mn], [round(v, 1) for v in fb], [round(v, 2) for v in en], [round(v, 2) for v in eb], [round(v, 2) for v in ec])
