"""Figures for the notebook, the report and the video. Every function returns the figure."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# One fixed colour and marker per strategy, so a strategy looks the same in every figure. Grey = the baseline.
STYLE = {
    "random": ("#666666", "o"),
    "spread": ("#f47230", "s"),
    "uncertainty": ("#257de0", "^"),
    "ucb": ("#00b894", "D"),
}
BLUES = LinearSegmentedColormap.from_list("blues", ["#eaf3fe", "#84b9f3", "#257de0", "#0e3d7e"])


def _clean(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)


def learning_curves(runs, metric="rmse"):
    """Mean over seeds as a line, the range from the best to the worst seed as a band."""
    labels = {
        "rmse": ("Map error (1 = always guessing the average)", "Error of the predicted map"),
        "gap": ("Distance from the strongest pixel (0 = found)", "Search for the strongest signal"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    n_seeds = len(next(iter(runs.values())))
    for strategy, group in runs.items():
        colour, marker = STYLE.get(strategy, (MUTED, "v"))
        scale = group[0].truth.std() if metric == "rmse" else 1.0
        curves = np.array([getattr(r, metric) for r in group]) / scale
        n = np.arange(curves.shape[1]) + len(group[0].measured) - curves.shape[1] + 1
        ax.fill_between(n, curves.min(0), curves.max(0), color=colour, alpha=0.10, linewidth=0)
        ax.plot(n, curves.mean(0), color=colour, linewidth=2, marker=marker, markevery=10, markersize=7, markeredgecolor="white", label=strategy)
    ax.set_xlabel("Spectra measured", color=MUTED)
    ax.set_ylabel(labels[metric][0], color=MUTED)
    ax.set_title(f"{labels[metric][1]} (line: mean of {n_seeds} runs, band: best to worst run)", loc="left", color=INK, fontsize=11)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=INK)
    _clean(ax)
    fig.tight_layout()
    return fig


def maps(image, run):
    """Overview with the measured points, the true map, the predicted map and the error."""
    shape = np.ptp(run.coords, axis=0) + 1
    origin = run.coords.min(0)
    half = origin[0]
    inner = np.asarray(image)[half : half + shape[0], half : half + shape[1]]
    truth, predicted = run.truth.reshape(shape), run.prediction.reshape(shape)
    low, high = truth.min(), truth.max()
    fig, axes = plt.subplots(1, 4, figsize=(14, 2.9))
    panels = [
        (inner, "Overview image and measured points", "gray", None, None),
        (truth, "True map (not seen by the model)", BLUES, low, high),
        (predicted, f"Predicted from {len(run.measured)} spectra", BLUES, low, high),
        (np.abs(predicted - truth), "Absolute error", BLUES, 0, None),
    ]
    for ax, (data, title, cmap, vmin, vmax) in zip(axes, panels):
        shown = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(shown, ax=ax, fraction=0.04, pad=0.02)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, length=0, labelsize=8)
    points = run.measured - origin
    axes[0].scatter(points[:, 1], points[:, 0], s=22, color=STYLE.get(run.strategy, (MUTED,))[0], edgecolor="white", linewidth=0.8)
    fig.tight_layout()
    return fig


def table_text(table):
    """The comparison as a markdown table, ready to paste into the README or the report."""
    lines = ["| Strategy | Map error, relative | Map error, mean ± SD | Distance from strongest pixel |", "|---|---|---|---|"]
    for name, row in table.items():
        lines.append(f"| {name} | {row['final_rmse_relative']:.3f} | {row['final_rmse_mean']:.4g} ± {row['final_rmse_std']:.2g} | {row['final_gap_mean']:.3f} |")
    return "\n".join(lines)
