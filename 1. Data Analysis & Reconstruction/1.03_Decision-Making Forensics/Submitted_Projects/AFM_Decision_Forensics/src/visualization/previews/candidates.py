"""Writes candidate positions, example decision steps and all picks per trace.

Run: python -m src.visualization.previews.candidates → dataset_preview/candidates/"""

import matplotlib.pyplot as plt

from src.data.loading import PREVIEW, ROOT, TRACES, candidate_table, load_trace
from src.visualization.style import save

EXAMPLE_STEPS = (0, 33, 66, 99)
GRAY = {"cmap": "gray", "vmin": 0, "vmax": 1}


def plot_steps(name: str, trace: list[dict]) -> plt.Figure:
    fig, axes = plt.subplots(2 * len(EXAMPLE_STEPS), 10, figsize=(12, 2.6 * len(EXAMPLE_STEPS)))
    for block, step in enumerate(EXAMPLE_STEPS):
        decision = trace[step]
        for i, ax in enumerate(axes[2 * block : 2 * block + 2].ravel()):
            ax.imshow(decision["patches"][i], **GRAY)
            ax.set_xticks([])
            ax.set_yticks([])
            chosen = i == decision["selected_candidate"]
            ax.set_title(f"s{step + 1}·c{i}" + (" ✓" if chosen else ""), fontsize=7,
                         color="red" if chosen else "black")
            for spine in ax.spines.values():
                spine.set(edgecolor="red" if chosen else "none", linewidth=3)
    fig.suptitle(f"{name}: example steps (shared scale 0–1, red = selected)")
    return fig


def plot_winners(name: str, trace: list[dict]) -> plt.Figure:
    fig, axes = plt.subplots(10, 10, figsize=(10, 10.5))
    for step, ax in enumerate(axes.ravel()):
        ax.imshow(trace[step]["selected_patch"], **GRAY)
        ax.set_title(str(step + 1), fontsize=7)
        ax.axis("off")
    fig.suptitle(f"{name}: selected patch per step (shared scale 0–1)")
    return fig


def main() -> None:
    path = PREVIEW / "candidates" / "candidate_positions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate_table().to_csv(path, index=False)
    print(f"Saved {path.relative_to(ROOT)}")

    for name in TRACES:
        trace = load_trace(name)
        save(plot_steps(name, trace), f"candidates/{name}_steps.png")
        save(plot_winners(name, trace), f"candidates/{name}_winners.png")


if __name__ == "__main__":
    main()
