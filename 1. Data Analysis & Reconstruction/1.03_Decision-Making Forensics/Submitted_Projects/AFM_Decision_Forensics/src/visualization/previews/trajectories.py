"""Plots pick paths, selection and offer density maps, and selected/offered ratios on the scan.

Run: python -m src.visualization.previews.trajectories → dataset_preview/trajectories/"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loading import GPT_TRACES, PATCH, TRACES, agent_image, candidate_table
from src.visualization.style import save

CENTER = PATCH // 2
CANDIDATE_POOLS = {
    "shared": (GPT_TRACES[0], "GPT 0, GPT 1 and all simulated runs"),
    "gpt_2": (GPT_TRACES[2], "GPT 2"),
}


def coverage(rows: pd.DataFrame, shape: tuple[int, int]) -> np.ndarray:
    """Number of patches in `rows` covering each pixel."""
    counts = np.zeros(shape)
    for r, c in zip(rows["row"], rows["col"]):
        counts[r : r + PATCH, c : c + PATCH] += 1
    return counts


def plot_coverage(image: np.ndarray, counts: np.ndarray, title: str, unit: str, vmax: float) -> plt.Figure:
    """One large coverage map over the scan."""
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.imshow(image, cmap="gray")
    shown = ax.imshow(counts, cmap="hot", alpha=0.6, vmin=0, vmax=vmax)
    fig.colorbar(shown, ax=ax, shrink=0.8, label=f"number of {unit} covering the pixel")
    ax.set_title(title)
    ax.axis("off")
    return fig


def trace_grid(title: str) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
    fig.suptitle(title, fontsize=14)
    for ax in axes.ravel():
        ax.axis("off")
    return fig, axes.ravel()


def main() -> None:
    image = agent_image()
    table = candidate_table()

    fig_path, axes_path = trace_grid("Offered candidates (gray) and selected path (color = step)")
    fig_density, axes_density = trace_grid("Selected-patch coverage")
    fig_ratio, axes_ratio = trace_grid("Selected / offered coverage (random = 0.05)")

    for name, ax_path, ax_density, ax_ratio in zip(TRACES, axes_path, axes_density, axes_ratio):
        rows = table[table["trace"] == name]
        chosen = rows[rows["selected"]].sort_values("step")

        ax_path.imshow(image, cmap="gray")
        ax_path.scatter(rows["col"] + CENTER, rows["row"] + CENTER, s=3, c="lightgray", alpha=0.4)
        ax_path.plot(chosen["col"] + CENTER, chosen["row"] + CENTER, c="white", lw=0.5, alpha=0.6)
        ax_path.scatter(chosen["col"] + CENTER, chosen["row"] + CENTER, s=18,
                        c=chosen["step"], cmap="plasma", edgecolors="black", linewidths=0.3)
        ax_path.set_title(name)

        selected = coverage(chosen, image.shape)
        offered = coverage(rows, image.shape)
        ax_density.imshow(image, cmap="gray")
        ax_density.imshow(selected, cmap="hot", alpha=0.6)
        ax_density.set_title(name)

        ratio = np.divide(selected, offered, out=np.full(image.shape, np.nan), where=offered > 0)
        shown = ax_ratio.imshow(ratio, cmap="RdBu_r", vmin=0, vmax=0.1)
        ax_ratio.set_title(name)

    fig_ratio.colorbar(shown, ax=axes_ratio.tolist(), shrink=0.6)
    save(fig_path, "trajectories/trajectories.png")
    save(fig_density, "trajectories/selection_density.png")
    save(fig_ratio, "trajectories/selection_ratio.png")

    pools = {pool: table[table["trace"] == trace] for pool, (trace, _) in CANDIDATE_POOLS.items()}
    offered = {pool: coverage(rows, image.shape) for pool, rows in pools.items()}
    vmax = max(o.max() for o in offered.values())
    for pool, (_, who) in CANDIDATE_POOLS.items():
        title = f"Offered-window coverage: {who}\n{len(pools[pool])} windows over 100 steps"
        save(plot_coverage(image, offered[pool], title, "offered windows", vmax),
             f"trajectories/offered_density_{pool}.png")

    gpt_01 = table[table["trace"] == GPT_TRACES[0]]  # GPT 1 was offered exactly the same windows
    title = f"Offered-window coverage: GPT 0 and GPT 1\n{len(gpt_01)} windows over 100 steps (identical for both)"
    save(plot_coverage(image, coverage(gpt_01, image.shape), title, "offered windows", vmax),
         "trajectories/offered_density_gpt_0_gpt_1.png")

    selected = {
        trace: coverage(table[(table["trace"] == trace) & table["selected"]], image.shape)
        for trace in GPT_TRACES[:2]
    }
    vmax = max(s.max() for s in selected.values())
    for index, (trace, counts) in enumerate(selected.items()):
        title = f"Selected-patch coverage: GPT {index}\n100 picks from the shared candidate pool"
        save(plot_coverage(image, counts, title, "selected patches", vmax),
             f"trajectories/selection_density_gpt_{index}.png")


if __name__ == "__main__":
    main()
