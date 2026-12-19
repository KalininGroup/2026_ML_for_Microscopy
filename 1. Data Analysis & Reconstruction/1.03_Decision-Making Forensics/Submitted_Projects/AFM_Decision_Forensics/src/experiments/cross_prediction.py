"""Predicts each run's decisions with every other run's formula and plots the accuracy matrix."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.feature_table import chosen_of, design, load_table, standardized
from src.data.loading import SHORT, TRACES
from src.experiments.common import OUT
from src.features.sets import ROUND2, WALL_SHAPE
from src.models.choice import cross_validate, cv_metrics, fit_weights, formula, pick_metrics
from src.visualization.style import save

FEATURES = ROUND2 + WALL_SHAPE
PENALTY = 3.0


def main() -> None:
    table = load_table()
    z = standardized(table, FEATURES)
    data = {t: (design(z[table["trace"] == t], FEATURES), chosen_of(table, t)) for t in TRACES}
    weights = {t: fit_weights(X, c, PENALTY) for t, (X, c) in data.items()}
    labels = [SHORT[t] for t in TRACES]
    matrix = pd.DataFrame(index=labels, columns=labels, dtype=float)  # rows: formula of, columns: predicting
    for a in TRACES:
        for b in TRACES:
            X, c = data[b]
            if a == b:
                acc = cv_metrics(cross_validate(formula(X, c, PENALTY), len(c)), c)["top1"].mean()
            else:
                acc = pick_metrics(X @ weights[a], c)["top1"].mean()
            matrix.loc[SHORT[a], SHORT[b]] = acc
    OUT.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(OUT / "cross_prediction.csv")
    print((matrix * 100).round(0).astype(int).to_string())

    fig, ax = plt.subplots(figsize=(8, 7))
    shown = ax.imshow(matrix.to_numpy(float) * 100, cmap="Blues", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(matrix.to_numpy(float)):
        ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else "#191919")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("decisions predicted")
    ax.set_ylabel("formula fitted on")
    fig.colorbar(shown, ax=ax, shrink=0.8, label="top-1 accuracy (%), random = 5 %")
    ax.set_title("Cross-prediction: does one agent's formula explain another's choices?\n(diagonal = cross-validated)")
    save(fig, "experiments/cross_prediction.png", root=OUT.parent)


if __name__ == "__main__":
    main()
