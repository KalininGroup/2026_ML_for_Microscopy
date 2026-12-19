"""Plots the per-term score contributions of the pick and the runner-up for one decision per GPT run.

Run: python -m src.visualization.figures.explain_step → results/final/explain_gpt_<i>.png"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from src.data.feature_table import design, load_table
from src.data.loading import GPT_TRACES, PATCH, RESULTS, SHORT, agent_image
from src.features.sets import POOL
from src.models.standardize import Standardizer
from src.visualization.style import INK, INK_SECONDARY, SERIES, save, style


def pick_step(scores: np.ndarray, chosen: np.ndarray) -> int:
    """A clear, correctly predicted step: the actual pick is top-ranked with the largest margin."""
    order = np.sort(scores, axis=1)
    margin = order[:, -1] - order[:, -2]
    correct = scores.argmax(axis=1) == chosen
    return int(np.argmax(np.where(correct, margin, -np.inf)))


def plot_explanation(trace: str, step: int, X: np.ndarray, corners: np.ndarray, chosen: int,
                     subset: list[int], w: np.ndarray, image: np.ndarray) -> plt.Figure:
    Xs = X[step][:, subset]
    scores = Xs @ w
    runner_up = int(np.argsort(-scores)[1]) if np.argmax(scores) == chosen else int(np.argmax(scores))
    contrib = (Xs - Xs.mean(axis=0)) * w  # per candidate, per term, relative to the step average
    names = [POOL[k] for k in subset]
    prob = softmax(scores)

    fig = plt.figure(figsize=(16, 6.5))
    left, right = fig.subfigures(1, 2, width_ratios=[1, 1.15])
    axes = left.subplots(4, 5)
    for cand, ax in zip(np.argsort(-scores), axes.ravel()):
        r, c = corners[step, cand]
        ax.imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        tag = "PICKED " if cand == chosen else "RUNNER-UP " if cand == runner_up else ""
        ax.set_title(f"{tag}{prob[cand]:.0%}", fontsize=7, weight="bold" if tag else "normal",
                     color=INK if tag else INK_SECONDARY)
        color = SERIES[0] if cand == chosen else SERIES[1] if cand == runner_up else None
        for spine in ax.spines.values():
            spine.set(edgecolor=color or "white", linewidth=3 if color else 0.5)
    left.suptitle(f"{SHORT[trace]}, step {step + 1}: the 20 candidates, sorted by the formula", color=INK)

    ax = right.subplots()
    y = np.arange(len(names))
    for offset, cand, label, color in ((-0.2, chosen, "picked", SERIES[0]), (0.2, runner_up, "runner-up", SERIES[1])):
        ax.barh(y + offset, contrib[cand], height=0.38, color=color, label=label, zorder=2)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_yticks(y, names, fontsize=9)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color="#e7e7e7", lw=0.6, zorder=0)
    ax.set_xlabel("contribution to the score vs the step's average candidate", color=INK_SECONDARY)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Why the pick wins: total {contrib[chosen].sum():+.2f} vs runner-up {contrib[runner_up].sum():+.2f}",
                 color=INK)
    style(ax)
    return fig


def main() -> None:
    results = pickle.loads((RESULTS / "final" / "_results.pkl").read_bytes())
    table = load_table()
    Z = Standardizer(table).transform(table)
    image = agent_image()
    for i, trace in enumerate(GPT_TRACES):
        r = results[trace]
        m = (table["trace"] == trace).to_numpy()
        X = design(Z[m], POOL)
        corners = table.loc[m, ["row", "col"]].to_numpy().reshape(-1, 20, 2)
        subset, w = r["formula"]
        step = pick_step(r["scores"], r["chosen"])
        save(plot_explanation(trace, step, X, corners, r["chosen"][step], subset, w, image),
             f"explain_gpt_{i}.png", root=RESULTS / "final")


if __name__ == "__main__":
    main()
