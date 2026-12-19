# Author: William W. Hyatt II

"""Plot model performance and training loss from the summary CSV files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import pandas as pd


HERE = Path(__file__).resolve().parent
INK, SECONDARY = "#102F40", "#405B68"
TEAL, INDIGO = "#007665", "#5348BF"
GREY, GRID = "#607D8E", "#DCE6EB"
METHODS = {
    "xgb": "XGBoost",
    "adaptive": "Adaptive ensemble",
    "pretrained": "Pretrained U-Net",
    "rescnn": "Residual CNN",
    "cnn": "Compact CNN",
    "force_min": "Force minimum",
}


def header(title, summary):
    """Add a title and a brief summary to the figure."""
    fig = plt.figure(figsize=(12, 5.65), facecolor="white")
    fig.text(.034, .899, title, fontsize=21, color=INK, fontweight="bold")
    fig.text(.034, .827, summary, fontsize=12.5, color=SECONDARY)
    return fig


def finish(fig, name):
    """Save the figure alongside the results and close it."""
    fig.savefig(HERE / name, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def performance():
    """Compare the predicted contact points with the human annotations for each model."""
    all_rows = pd.read_csv(HERE / "performance.csv")
    df = all_rows[all_rows.subset == "overall"].set_index("method").loc[list(METHODS)]
    a, b = df.loc["adaptive"], df.loc["xgb"]
    gain = int(a.fixed_over_5_labels - a.new_over_5_labels)
    extra = int(a.over_50 - b.over_50)
    fig = header(
        "Contact prediction on seven held-out grids",
        f"Adaptive matches {gain} more annotations within ±5 samples than XGBoost, "
        f"with {extra} more errors over 50 samples.",
    )
    settings = [
        (.246, .226, "Within ±5 samples", f"{int(b.annotations):,} annotations", [70, 75, 80],
         (69, 85), df.within_5 * 100, "{:.2f}%"),
        (.515, .19, "Mean absolute error", "Samples per annotation", [0, 2, 4, 6, 8],
         (0, 9.2), df.mae_points, "{:.2f}"),
        (.765, .196, "Errors over 50", f"Curves out of {int(b.traces):,}", [0, 10, 20, 30],
         (0, 35), df.over_50, "{:.0f}"),
    ]
    for j, (start, width, title, sub, ticks, limits, metric, fmt) in enumerate(settings):
        fig.text(start, .728, title, fontsize=12.7, fontweight="bold", color=INK)
        fig.text(start, .679, sub, fontsize=11, color=SECONDARY)
        ax = fig.add_axes([start, .162, width, .48])
        ax.set_axisbelow(True)
        ax.set_xlim(limits)
        ax.set_ylim(len(df) - .5, -.5)
        ax.set_yticks([])
        ax.set_xticks(ticks, [f"{i}%" if j == 0 else str(i) for i in ticks])
        ax.grid(axis="x", color=GRID, linewidth=.9)
        for i, (method, value) in enumerate(metric.items()):
            color = {"xgb": TEAL, "adaptive": INDIGO}.get(method, GREY)
            weight = "bold" if i < 2 else "normal"
            text_color = color if i < 2 else INK
            if j == 0:
                ax.text(.034, i, METHODS[method], va="center", color=text_color,
                        fontweight=weight, transform=matplotlib.transforms.blended_transform_factory(
                            fig.transFigure, ax.transData), fontsize=12)
                ax.scatter(value, i, s=95, color=color, edgecolors="none")
            else:
                ax.barh(i, value, height=.31, color=color)
            ax.annotate(fmt.format(value), xy=(value, i), xytext=(10 if j == 0 else 6, 0),
                        textcoords="offset points", va="center", color=text_color,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                        fontweight=weight, fontsize=11)
    fig.text(.034, .037, "Errors over 50 samples count each curve once, using the closest human mark.",
             fontsize=11, color=SECONDARY)
    finish(fig, "performance.png")


def training():
    """Plot the average loss and range across the three runs for each training method."""
    df = pd.read_csv(HERE / "training.csv")
    fig = header(
        "U-Net training on the full dataset",
        "Lines show means across three seeds. Shading spans the lowest and highest losses.",
    )
    for left, title, subtitle in [
        (.077, "Masked force reconstruction", "Smooth L1 loss on hidden samples"),
        (.571, "Supervised contact prediction", "Combined training loss, epochs 2–20"),
    ]:
        fig.text(left, .724, title, fontsize=13, color=INK, fontweight="bold")
        fig.text(left, .669, subtitle, fontsize=11.25, color=SECONDARY)
    ax = fig.add_axes([.077, .175, .37, .44])
    bx = fig.add_axes([.571, .175, .37, .44])
    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color=GRID, linewidth=.9)
    ax.set(xscale="log", yscale="log", xlim=(91, 17600), ylim=(.032, .4))
    ax.set_xticks([100, 500, 2_000, 10_000], ["100", "500", "2,000", "10,000"])
    ax.set_yticks([.04, .08, .16, .32], ["0.04", "0.08", "0.16", "0.32"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Optimizer step  ·  Both axes logarithmic", labelpad=11)
    bx.set(xlim=(1.6, 20.4), ylim=(3.09, 3.32))
    bx.set_xticks([2, 5, 10, 15, 20])
    bx.set_yticks([3.1, 3.15, 3.2, 3.25, 3.3], ["3.10", "3.15", "3.20", "3.25", "3.30"])
    bx.set_xlabel("Supervised epoch", labelpad=11)
    for panel, stage, arm, label, color, style in [
        (ax, "pretrain", "pretrained", "Pretrained", TEAL, "-"),
        (bx, "finetune", "scratch", "From scratch", INDIGO, "--"),
        (bx, "finetune", "pretrained", "Pretrained", TEAL, "-"),
    ]:
        rows = df[(df.stage == stage) & (df.arm == arm) & (df.step > 1)].sort_values("step")
        panel.fill_between(rows.step, rows["min"], rows["max"], color=color, alpha=.14, lw=0)
        panel.plot(rows.step, rows["mean"], color=color, lw=2.3, label=label, linestyle=style)
        panel.scatter(rows.step.iloc[-1], rows["mean"].iloc[-1], color=color, s=30, zorder=4)
    bx.legend(loc="upper right", facecolor="white", edgecolor="none", framealpha=1,
              fontsize=11, labelcolor=INK)
    first = df[(df.stage == "finetune") & (df.step == 1)].set_index("arm")["mean"]
    fig.text(.034, .026, f"Epoch 1 means were {first['pretrained']:.3f} with pretraining "
             f"and {first['scratch']:.3f} from scratch. The two panels use different objectives.",
             fontsize=10.7, color=SECONDARY)
    finish(fig, "training.png")


if __name__ == "__main__":
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": SECONDARY,
        "xtick.color": SECONDARY, "ytick.color": SECONDARY,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 6,
        **{f"axes.spines.{side}": False for side in ("top", "right", "left", "bottom")},
    }):
        performance()
        training()
