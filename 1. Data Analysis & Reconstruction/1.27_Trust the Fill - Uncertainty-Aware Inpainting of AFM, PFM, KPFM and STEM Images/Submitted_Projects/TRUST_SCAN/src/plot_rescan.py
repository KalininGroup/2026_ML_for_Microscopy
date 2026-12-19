"""Grafica out/rescan.json: error vs. fraccion de lineas re-medidas, por conjunto y estrategia."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import OUT_DIR  # noqa: E402

LABELS = {"uncertainty": "chosen by uncertainty", "uniform": "evenly spaced", "random": "random"}
COLORS = {"uncertainty": "#d95f02", "uniform": "#1b9e77", "random": "#7570b3"}
TITLES = {"afm_height": "AFM height", "pfm_amplitude": "PFM amplitude", "topography": "AFM topography",
          "kpfm": "KPFM", "stem": "HAADF-STEM"}


def main():
    with open(os.path.join(OUT_DIR, "rescan.json")) as f:
        r = json.load(f)
    names = [n for n in TITLES if n in r]
    ncols = 3
    nrows = -(-len(names) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.6 * nrows), squeeze=False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for ax, ds in zip(axes.ravel(), names):
        for strat, label in LABELS.items():
            xs = sorted(float(b) for b in r[ds][strat])
            ys = [r[ds][strat][str(b)] for b in xs]
            ax.plot([100 * x for x in xs], ys, marker="o", ms=3, label=label, color=COLORS[strat])
        ax.set_title(TITLES[ds], fontsize=10)
        ax.set_xlabel("% of missing lines re-measured", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("NRMSE on remaining gaps", fontsize=8)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Uncertainty-guided rescanning (50% of lines skipped at start)", fontsize=11)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "rescan_curves.png")
    fig.savefig(out, dpi=150)
    print("guardado", out)


if __name__ == "__main__":
    main()
