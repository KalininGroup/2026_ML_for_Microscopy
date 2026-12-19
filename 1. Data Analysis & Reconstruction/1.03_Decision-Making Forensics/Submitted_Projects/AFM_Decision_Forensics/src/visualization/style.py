"""Shared figure style (colours, axes) and saving."""

from pathlib import Path

import matplotlib.pyplot as plt

from src.data.loading import PREVIEW, ROOT

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")  # categorical slots 1–7
PREFERS, AVOIDS, NEUTRAL = "#257de0", "#ec4647", "#c2c2c2"
INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"


def style(ax: plt.Axes) -> None:
    """Hairline axes, no top/right spines."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)


def save(fig: plt.Figure, relative_path: str, root: Path = PREVIEW) -> Path:
    """Save a figure under `root` (default `dataset_preview/`) and close it."""
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)}")
    return path
