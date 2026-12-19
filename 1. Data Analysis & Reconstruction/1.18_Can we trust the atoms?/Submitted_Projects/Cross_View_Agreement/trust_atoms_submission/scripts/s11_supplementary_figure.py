"""Supplementary Figure S1 (replication, 470 held-out synthetic scenes) from cached results.

Reads outputs/replication/replication_results.json only. Writes to
outputs/figures_supplementary/ (or --out); never touches the original figures.
Colours follow Figure 2 (Official-G blue, Official-R orange, Agreement aqua, Combined yellow);
the post-hoc raw-count comparator is magenta and dashed.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "outputs/figures_supplementary"))
OUT = Path(ap.parse_args().out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "outputs/replication/replication_results.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
GRAY, INK, INK2 = "#8a8a8a", "#191919", "#666666"
SC = [("official_gaussian", "Official (Gaussian view)", "#257de0", "o", "-"),
      ("official_raw", "Official (Raw view)", "#f47230", "s", "-"),
      ("agreement", "Agreement", "#00b894", "^", "-"),
      ("combined", "Combined (τ=0.5 px; pre-registered primary)", "#f2a600", "D", "-"),
      ("raw_count", "Raw count (POST HOC comparator)", "#ee7fac", "v", "--")]
rel = R["reliability"]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, (key, ylab) in zip(axes[:2], [("accepted_failure_rate", "Accepted failure rate (F1 < 0.8)"),
                                      ("mean_error_px", "Mean matched error of accepted (px)")]):
    rnd = rel["random"]["fine_curve"]
    cov = [c["coverage"] for c in rnd]
    ax.fill_between(cov, [c[key + "_p2.5"] for c in rnd], [c[key + "_p97.5"] for c in rnd], color=GRAY, alpha=0.18, lw=0)
    ax.plot(cov, [c[key] for c in rnd], color=GRAY, lw=1.5, ls="--", label="Random ranking (mean, 95% band)")
    for s, lab, c, mk, ls in SC:
        fine = rel[s]["fine_curve"]
        ax.plot([p["coverage"] for p in fine], [p[key] for p in fine], color=c, lw=2, ls=ls)
        off = rel[s]["official_curve"]
        ax.scatter([p["coverage"] for p in off], [p[key] for p in off], color=c, marker=mk, s=40,
                   edgecolors="white", linewidths=1, zorder=4, label=lab)
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Retained-image coverage")
    ax.set_ylabel(ylab)
axes[0].set_title("(a) Failure rate among retained images", loc="left", color=INK)
axes[1].set_title("(b) Localization error among retained images", loc="left", color=INK)

ax = axes[2]
levels = sorted(R["within_noise_spearman"])
x = list(range(len(levels)))
for s, lab, c, mk, ls in SC:
    if s == "official_raw":
        continue
    ax.plot(x, [R["within_noise_spearman"][lv][s]["rho_f1"] for lv in levels], color=c, lw=2, ls=ls, marker=mk,
            ms=6, markeredgecolor="white", markeredgewidth=1)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xticks(x, [lv.replace("noise-", "") for lv in levels])
ax.set_xlabel("Nominal noise index (00 = least noisy)")
ax.set_ylabel("Spearman ρ(score, image F1) within level")
ax.set_title("(c) Within-noise-level ranking (470 images per level;\nOfficial-Raw omitted for legibility)", loc="left", color=INK)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
n_fail = sum(1 for _ in R["failures"])
fig.suptitle("Supplementary Figure S1. Held-out synthetic replication of the frozen method "
             f"(470 scenes, 5640 images, {n_fail} official failures) — same generator as the benchmark; "
             "not experimental validation", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(rect=(0, 0.1, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"figS1_replication_reliability.{ext}", bbox_inches="tight",
                metadata={"CreationDate": None} if ext == "pdf" else None)  # deterministic PDF
print(OUT / "figS1_replication_reliability.png")
