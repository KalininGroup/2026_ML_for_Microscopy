"""Plot measured response errors and geometry-level uncertainty from score.py."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from exchange import rows


def plot(root):
    data = rows(root / "test" / "curves.csv")
    palette = [
        ("Atomap", "Atomap", "#71889F"),
        ("Atomap_fit", "Atomap + fit", "#D38C22"),
        ("v0_37_centroid", "U-Net centroid", "#525962"),
        ("v0_37_adaptive", "U-Net + fit", "#2675D9"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.35), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.22, top=0.72, wspace=0.12)
    for ax, kind, title in zip(
        axes,
        ["inplane", "within", "gap"],
        ["In plane", "Within block", "Between blocks"],
    ):
        ax.axhline(0, color="#7A8890", lw=0.8)
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left", pad=10)
        for key, label, color in palette:
            series = sorted(
                (
                    float(r["delta_pm"]),
                    float(r["measured_pm"]) - float(r["truth_pm"]),
                    float(r["lo95"]) - float(r["truth_pm"]),
                    float(r["hi95"]) - float(r["truth_pm"]),
                )
                for r in data
                if r["change"] == kind and r["method"] == key and r["set"] == "common"
            )
            x, y, lo, hi = np.array(series).T
            ax.plot(x, y, "o-", ms=3, lw=1.6, color=color, label=label)
            if key == "v0_37_adaptive":
                ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
        ax.grid(axis="y", color="#EBEEF1", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
    axes[0].set_ylabel("Measured minus true change (pm)", fontsize=10)
    fig.text(
        0.085,
        0.915,
        "Spacing response on 12 held-out synthetic geometries",
        fontsize=15,
        fontweight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.075, 0.895),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(0.53, 0.105, "Injected change (pm)", fontsize=10, ha="center")
    fig.text(
        0.085,
        0.035,
        "Gaussian rerenders  /  Common pairs relative to zero  /  Shading shows the 95% geometry bootstrap interval for U-Net + fit.",
        fontsize=8.5,
        color="#455564",
    )
    fig.savefig(root / "response.png", dpi=160)


if __name__ == "__main__":
    import sys

    plot(Path(sys.argv[1]))
