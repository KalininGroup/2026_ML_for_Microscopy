"""Final figure 04: distance between the two dark lines, rule (b), per pixel size.
Smooth curves = Gaussian kernel density of the readable measurements.
Reads results/separation_ruleb.csv. Writes results/figures_final/04_thickness.png.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from profile_check import OUT

TEXT, TEXT2, GRIDC = "#191919", "#666666", "#e6e6e6"
SERIES = {"3.38": "#257de0", "5.51": "#f47230"}   # validated default slots 1, 2
NAMES = {"3.38": "3.38 nm pixels (4 images)", "5.51": "5.51 nm pixels (4 images)"}


def main():
    d = pd.read_csv(OUT / "separation_ruleb.csv")
    d = d[d.image.str.startswith("TEM")]
    d["grp"] = d.px.round(2).map(lambda p: f"{p:.2f}")
    x = np.linspace(0, 320, 641)
    plt.rcParams.update({"font.size": 12, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ymax = 0
    curves = {}
    for g in ("3.38", "5.51"):
        v = d[(d.grp == g) & d.readable].sep.values
        y = gaussian_kde(v)(x) * 10       # share of measurements per 10 nm
        curves[g] = (v, y)
        ymax = max(ymax, y.max())
    for g, (v, y) in curves.items():
        n_all = int((d.grp == g).sum())
        ax.fill_between(x, y, color=SERIES[g], alpha=0.15, lw=0)
        ax.plot(x, y, color=SERIES[g], lw=2,
                label=f"{NAMES[g]}: {len(v)} of {n_all} measurements")
        med = np.median(v)
        ax.axvline(med, color=SERIES[g], lw=2, ls="--")
        left = g == "3.38"
        ax.text(med + (-3 if left else 3), ymax * 1.04, f"median {med:.0f} nm",
                ha="right" if left else "left", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_xlim(0, 320)
    ax.set_ylim(0, ymax * 1.15)
    ax.set_xlabel("distance between the two dark lines, nm")
    ax.set_ylabel("share of measurements (per 10 nm)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRIDC, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRIDC)
    ax.legend(frameon=False, loc="upper right", fontsize=10.5, bbox_to_anchor=(1.0, 0.86))
    ax.set_title("The two dark lines are 117–135 nm apart (median)\n"
                 "(but the value depends on pixel size, so the groups are shown apart)",
                 fontsize=13, color=TEXT, loc="left")

    # inset: image 05
    v05 = d[(d.image == "TEM 05") & d.readable].sep.values
    n05 = int((d.image == "TEM 05").sum())
    ins = ax.inset_axes([0.71, 0.14, 0.27, 0.28])
    ins.hist(v05, bins=np.arange(0, 330, 20), color="#9c9c9c", rwidth=0.85)
    ins.set_xlim(0, 320)
    ins.set_title(f"coarsest image: {len(v05)} of {n05} measurements,\nnot usable",
                  fontsize=9.5, color=TEXT)
    ins.tick_params(labelsize=8)
    ins.set_yticks([])
    for sp in ("top", "right", "left"):
        ins.spines[sp].set_visible(False)
    fig.tight_layout()
    out = OUT / "figures_final"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "04_thickness.png", dpi=200)
    print("saved:", out / "04_thickness.png")


if __name__ == "__main__":
    main()
