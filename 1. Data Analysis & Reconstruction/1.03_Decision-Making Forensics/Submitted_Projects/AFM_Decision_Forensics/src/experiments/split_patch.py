"""Tests features for a patch split in two (half contrast, profile variance, centre gradient)."""

import numpy as np
from scipy.ndimage import gaussian_filter

from src.data.feature_table import load_table
from src.data.loading import PATCH, agent_image
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import LINEAR


def split_features(p: np.ndarray) -> dict[str, float]:
    gy, gx = np.gradient(gaussian_filter(p, sigma=1, mode="reflect"))
    return {
        "half_contrast": max(abs(p[:10].mean() - p[10:].mean()), abs(p[:, :10].mean() - p[:, 10:].mean())),
        "profile_variance": max(p.mean(axis=1).var(), p.mean(axis=0).var()),
        "center_gradient": np.hypot(gx, gy)[7:13, 7:13].mean(),
    }


if __name__ == "__main__":
    table = load_table()
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    values = {(r, c): split_features(image[r : r + PATCH, c : c + PATCH].astype(float))
              for r, c in windows.itertuples(index=False)}
    for name in ("half_contrast", "profile_variance", "center_gradient"):
        table[name] = [values[(r, c)][name] for r, c in zip(table["row"], table["col"])]
    sets = {"15 linear": LINEAR, "+half_contrast": LINEAR + ["half_contrast"],
            "+profile_variance": LINEAR + ["profile_variance"], "+center_gradient": LINEAR + ["center_gradient"]}
    save_and_print(compare_feature_sets(table, sets, penalty=1.0), "split_patch")
