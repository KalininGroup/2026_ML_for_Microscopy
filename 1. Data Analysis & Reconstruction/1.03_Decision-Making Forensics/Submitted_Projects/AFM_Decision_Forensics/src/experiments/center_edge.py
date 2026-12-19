"""Tests a centre-edge feature (edge energy in the central 10×10 px) on top of the linear terms."""

import numpy as np
from scipy.ndimage import gaussian_filter

from src.data.feature_table import load_table
from src.data.loading import PATCH, agent_image
from src.experiments.common import compare_feature_sets, save_and_print
from src.features.sets import LINEAR

CENTER = (slice(5, 15), slice(5, 15))


def center_edge_share(patch: np.ndarray) -> float:
    gy, gx = np.gradient(gaussian_filter(patch, sigma=1, mode="reflect"))
    energy = gx**2 + gy**2
    return energy[CENTER].sum() / max(energy.sum(), 1e-12)


if __name__ == "__main__":
    table = load_table()
    image = agent_image()
    windows = table[["row", "col"]].drop_duplicates()
    values = {(r, c): center_edge_share(image[r : r + PATCH, c : c + PATCH].astype(float))
              for r, c in windows.itertuples(index=False)}
    table["center_edge_share"] = [values[(r, c)] for r, c in zip(table["row"], table["col"])]
    sets = {"15 linear": LINEAR, "+center_edge_share": LINEAR + ["center_edge_share"]}
    save_and_print(compare_feature_sets(table, sets, penalty=1.0), "center_edge")
