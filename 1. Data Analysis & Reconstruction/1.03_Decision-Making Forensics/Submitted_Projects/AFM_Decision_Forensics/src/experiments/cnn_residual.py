"""Trains a CNN per GPT run, scores all scan windows, regresses the scores on the formula terms and plots the windows with the largest residual."""

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.feature_table import chosen_of, load_table
from src.data.loading import GPT_TRACES, PATCH, RESULTS, SHORT, agent_image
from src.data.window_grid import load_window_grid, spread_out
from src.models.black_box import DEVICE, train_scorer, window_pixels
from src.models.standardize import Standardizer
from src.visualization.style import INK, save


def cnn_window_scores(table, trace: str, grid) -> np.ndarray:
    m = (table["trace"] == trace).to_numpy()
    pixels = torch.tensor(window_pixels(table.loc[m, "row"].to_numpy(), table.loc[m, "col"].to_numpy())
                          .reshape(-1, 20, PATCH, PATCH), dtype=torch.float32, device=DEVICE)
    chosen = torch.tensor(chosen_of(table, trace), device=DEVICE)
    no_features = torch.zeros(len(chosen), 20, 0, device=DEVICE)
    scores = []
    for seed in range(3):
        model = train_scorer(pixels, no_features, chosen, seed)
        all_windows = torch.tensor(window_pixels(grid["row"].to_numpy(), grid["col"].to_numpy()),
                                   dtype=torch.float32, device=DEVICE)[None]
        with torch.no_grad():
            s = model(all_windows, torch.zeros(1, all_windows.shape[1], 0, device=DEVICE))[0].cpu().numpy()
        scores.append((s - s.mean()) / s.std())
    return np.mean(scores, axis=0)


def main() -> None:
    table, grid, image = load_table(), load_window_grid(), agent_image()
    Zg = Standardizer(table).transform(grid).to_numpy()
    design = np.column_stack([Zg, np.ones(len(Zg))])
    corners = grid[["row", "col"]].to_numpy()
    fig, axes = plt.subplots(len(GPT_TRACES), 12, figsize=(14, 1.45 * len(GPT_TRACES) + 0.5))
    for row, trace in enumerate(GPT_TRACES):
        cnn = cnn_window_scores(table, trace, grid)
        coef, *_ = np.linalg.lstsq(design, cnn, rcond=None)
        residual = cnn - design @ coef
        r2 = 1 - residual.var() / cnn.var()
        print(f"{SHORT[trace]}: formula terms explain {r2:.0%} of the CNN's window scores", flush=True)
        for col, i in enumerate(spread_out(np.argsort(-residual), corners, 12)):
            r, c = corners[i]
            axes[row, col].imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(f"{SHORT[trace]}\nR² {r2:.0%}", rotation=0, ha="right", va="center", color=INK)
    fig.suptitle("Windows the CNN likes far more than the formula's 21 terms explain (largest positive residual)",
                 color=INK, y=1.02)
    save(fig, "experiments/cnn_residual.png", root=RESULTS)


if __name__ == "__main__":
    main()
