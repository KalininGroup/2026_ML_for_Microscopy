"""Figure: distribution of random_upgrade (seeds 0-19) versus deterministic controls."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INK, INK2 = "#191919", "#666666"
C = {"random_upgrade": "#257de0", "quality_gate": "#f47230", "always_low": "#666666",
     "always_high": "#191919"}

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, method in zip(axes, ["fitted", "otsu"]):
    d = pd.read_csv(ROOT / f"results/random_sweep/{method}/random_sweep.csv")
    tm = json.loads((ROOT / f"results/baselines/{method}/summary.json").read_text())
    tm = tm["policies"]["training_mean"]["mae_pp"]
    rng = np.random.default_rng(0)
    for i, f in enumerate([0.25, 0.5, 0.75]):
        r = d[(d.policy == "random_upgrade") & (d.upgrade_fraction == f)].mae_pp.values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(r)), r, s=22, color=C["random_upgrade"],
                   alpha=0.7, edgecolor="white", linewidth=0.8,
                   label="random (20 semillas)" if i == 0 else None)
        ax.plot([i - 0.2, i + 0.2], [r.mean()] * 2, color=C["random_upgrade"], lw=2)
        q = d[(d.policy == "quality_gate") & (d.upgrade_fraction == f)].mae_pp.item()
        ax.scatter([i + 0.3], [q], marker="D", s=40, color=C["quality_gate"], edgecolor="white",
                   label="quality gate" if i == 0 else None, zorder=3)
    lo = d[d.policy == "always_low"].mae_pp.iloc[0]
    hi = d[d.policy == "always_high"].mae_pp.iloc[0]
    for y, lab, ls in [(lo, "always low", "--"), (hi, "always high", ":"), (tm, "training mean", "-.")]:
        ax.axhline(y, color=INK2, lw=1, ls=ls)
        ax.text(2.45, y, f" {lab} {y:.2f}", va="bottom", fontsize=8, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_xticks([0, 1, 2], ["0.25", "0.5", "0.75"])
    ax.set_xlim(-0.5, 3.5)
    ax.set_xlabel("upgrade fraction (a BSE high)")
    ax.set_title(f"umbral {method}", fontsize=11, color=INK, loc="left")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("fraction MAE, macro per specimen (pp)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Starter: random_upgrade with seeds 0-19 (bar = mean)", fontsize=12, x=0.01, ha="left")
fig.tight_layout()
out = ROOT / "figures/random_sweep.png"
fig.savefig(out, dpi=150)
print(out)
