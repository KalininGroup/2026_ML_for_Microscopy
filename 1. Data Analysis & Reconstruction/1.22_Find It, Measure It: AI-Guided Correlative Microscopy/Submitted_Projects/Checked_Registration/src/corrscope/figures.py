"""The few figures of the report, drawn from arrays that are already registered.

Every function takes arrays and returns a matplotlib figure; reading the stacks and writing
the files is the job of ``scripts/make_figures.py``. No number is computed here that an analysis
script does not already report: the figures show the maps, the scripts give the numbers.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed

import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy import ndimage  # noqa: E402

from corrscope import recommend, register  # noqa: E402

INK, MUTED = "#191919", "#666666"
SERIES = ("#257de0", "#f47230", "#00b894")  # categorical order: fixed, never cycled
PANEL = 3.2  # inches per image panel


def undo_shift(a: np.ndarray, shift: tuple[int, int]) -> np.ndarray:
    """Move a registered map back by ``shift`` (dy, dx): the placement before the correction."""
    return register.shift_map(a, -int(shift[0]), -int(shift[1]))


def _show(ax, a: np.ndarray, title: str, cmap: str | ListedColormap = "gray", limits: tuple[float, float] | None = None):
    lo, hi = limits or tuple(np.nanpercentile(a, [1, 99]))
    image = ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    return image


def _scale_bar(ax, pixel_um: float | None, cols: int) -> None:
    """A bar of a round length, about a fifth of the frame wide, in the lower left corner."""
    if not pixel_um:
        return
    target = 0.2 * cols * pixel_um
    length = min((1, 2, 5, 10, 20, 50, 100), key=lambda v: abs(v - target))
    x0, y0 = 0.05 * cols, 0.93 * cols
    outline = [patheffects.withStroke(linewidth=2.5, foreground="black")]  # readable on any background
    ax.plot([x0, x0 + length / pixel_um], [y0, y0], color="white", linewidth=3, solid_capstyle="butt",
            path_effects=[patheffects.withStroke(linewidth=5, foreground="black")])
    ax.text(x0, y0 - 0.025 * cols, f"{length} µm", color="white", fontsize=8, va="bottom", path_effects=outline)


def registration(fast: np.ndarray, afm: np.ndarray, shift: tuple[int, int], pixel_um: float | None = None,
                 before: str = "stored placement") -> Figure:
    """Fast relief signal next to the AFM slope magnitude, before and after the correction.

    ``afm`` is the registered map; ``shift`` (dy, dx, in pixels of these arrays) is the correction
    that was applied to it, so the "before" panel is the same map moved back. A cross marks the
    same pixel in all panels: the strongest point of the smoothed fast signal inside the area
    that both AFM placements cover.
    """
    before_map = undo_shift(afm, shift)
    smooth = ndimage.gaussian_filter(np.nan_to_num(fast, nan=float(np.nanmedian(fast))), 4.0)
    smooth = np.where(np.isfinite(afm) & np.isfinite(before_map), smooth, -np.inf)
    row, col = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    fig, axes = plt.subplots(1, 3, figsize=(3 * PANEL, PANEL + 0.4), constrained_layout=True)
    _show(axes[0], fast, "BSD slope magnitude (fast)")
    _show(axes[1], recommend.gradient_magnitude(before_map), f"AFM slope magnitude, {before}")
    _show(axes[2], recommend.gradient_magnitude(afm), "AFM slope magnitude, corrected")
    for ax in axes:
        ax.set_facecolor("#d9d9d9")  # where a map has no data
        ax.axhline(row, color=SERIES[1], linewidth=0.8)
        ax.axvline(col, color=SERIES[1], linewidth=0.8)
        _scale_bar(ax, pixel_um, fast.shape[1])
    return fig


def height_comparison(saved: np.ndarray, afm: np.ndarray, to_nm: float = 1e3, pixel_um: float | None = None) -> Figure:
    """Saved BSD height and AFM height on one colour scale (plane removed), and one against the other."""
    valid = np.isfinite(saved) & np.isfinite(afm)
    a = np.where(valid, register.remove_plane(np.nan_to_num(saved), valid), np.nan) * to_nm
    b = np.where(valid, register.remove_plane(np.nan_to_num(afm), valid), np.nan) * to_nm
    a, b = a - np.nanmean(a), b - np.nanmean(b)
    limit = float(np.nanpercentile(np.abs(np.concatenate([a[valid], b[valid]])), 99))
    fig, axes = plt.subplots(1, 3, figsize=(3 * PANEL + 0.6, PANEL + 0.4), constrained_layout=True)
    _show(axes[0], a, "Saved BSD height", "viridis", (-limit, limit))
    image = _show(axes[1], b, "AFM height", "viridis", (-limit, limit))
    for ax in axes[:2]:
        ax.set_facecolor("#d9d9d9")
        _scale_bar(ax, pixel_um, saved.shape[1])
    bar = fig.colorbar(image, ax=axes[:2], shrink=0.8)
    bar.set_label("height (nm)", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    ax = axes[2]
    ax.hexbin(a[valid], b[valid], gridsize=60, bins="log", cmap="Blues", mincnt=1, extent=(-limit, limit, -limit, limit))
    slope = float(a[valid] @ b[valid] / (a[valid] @ a[valid]))  # AFM = slope * saved, as in brass_height_check.py
    ends = np.array([-limit, limit])
    ax.plot(ends, ends, color=MUTED, linewidth=1, linestyle="--", label="equal heights")
    ax.plot(ends, slope * ends, color=SERIES[1], linewidth=2, label="least squares")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("saved BSD height (nm)", color=MUTED, fontsize=9)
    ax.set_ylabel("AFM height (nm)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return fig


def names_by_rank(classes: np.ndarray, channel: np.ndarray, low_to_high: list[str]) -> list[str]:
    """Name each class label (0, 1, ...) by the rank of its mean in ``channel``, lowest first.

    k-means numbers its classes arbitrarily; the name must follow what the class is, not its number.
    """
    means = [float(np.nanmean(channel[classes == j])) for j in range(len(low_to_high))]
    names = [""] * len(low_to_high)
    for rank, label in enumerate(np.argsort(means)):
        names[int(label)] = low_to_high[rank]
    return names


def class_maps(fields: dict[str, tuple[np.ndarray, np.ndarray, list[str], str]]) -> Figure:
    """Per field: the SE image above the class map.

    ``fields`` maps a title to (se, classes, class names by label, what the classes were made from).
    """
    fig, axes = plt.subplots(2, len(fields), figsize=(len(fields) * PANEL, 2 * PANEL + 0.8), constrained_layout=True, squeeze=False)
    for column, (title, (se, classes, names, source)) in enumerate(fields.items()):
        _show(axes[0, column], se, f"{title}: SE image")
        cmap = ListedColormap(SERIES[: len(names)]).with_extremes(bad="#d9d9d9")
        _show(axes[1, column], np.ma.masked_invalid(classes), f"classes from {source}", cmap, (-0.5, len(names) - 0.5))
        handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[j]) for j in range(len(names))]
        axes[1, column].legend(handles, names, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=len(names))
    return fig


def capture_curves(fields: dict[str, dict[str, np.ndarray]], budget: float = 0.2) -> Figure:
    """Share of the slow measurement's total captured against the share of tiles measured.

    ``fields`` maps a title to per-tile arrays: ``truth`` and one array per score (drawn in the
    order given, first two in colour). The oracle (the truth as its own score) and the expected
    random plan (the diagonal) bracket what a score can do.
    """
    fig, axes = plt.subplots(1, len(fields), figsize=(len(fields) * 2.7, 3.1), constrained_layout=True, squeeze=False, sharey=True)
    for ax, (title, table) in zip(axes[0], fields.items(), strict=True):
        truth = table["truth"]
        ax.plot(*recommend.capture_curve(truth, truth), color=MUTED, linewidth=1, linestyle=":", label="oracle")
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="random (expected)")
        for colour, (name, score) in zip(SERIES, ((k, v) for k, v in table.items() if k != "truth"), strict=False):
            ax.plot(*recommend.capture_curve(score, truth), color=colour, linewidth=2, label=name)
        ax.axvline(budget, color=MUTED, linewidth=0.8)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("share of tiles measured", color=MUTED, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    axes[0, 0].set_ylabel("share of AFM roughness captured", color=MUTED, fontsize=9)
    return fig
