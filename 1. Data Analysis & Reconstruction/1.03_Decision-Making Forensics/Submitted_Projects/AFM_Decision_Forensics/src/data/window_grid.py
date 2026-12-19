"""Computes patch features for every 20×20 window of the scan (used by the reward maps).

Run: python -m src.data.window_grid → results/cache/window_features.csv"""

from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.data.loading import PATCH, ROOT, agent_image
from src.features.patch import describe
from src.models.cache import CACHE_DIR

PATH = CACHE_DIR / "window_features.csv"
_IMAGE = None


def _init() -> None:
    global _IMAGE
    _IMAGE = agent_image()


def _row_features(r: int) -> list[dict]:
    return [{"row": r, "col": c} | describe(_IMAGE[r : r + PATCH, c : c + PATCH])
            for c in range(_IMAGE.shape[1] - PATCH + 1)]


def load_window_grid() -> pd.DataFrame:
    return pd.read_csv(PATH)


def spread_out(order: np.ndarray, corners: np.ndarray, n: int, min_distance: int = 12) -> list[int]:
    """First n indices of `order` whose windows are at least `min_distance` px (Chebyshev) from all earlier ones."""
    kept: list[int] = []
    for i in order:
        if all(np.abs(corners[i] - corners[k]).max() >= min_distance for k in kept):
            kept.append(int(i))
            if len(kept) == n:
                break
    return kept


def main(processes: int = 5) -> None:
    rows = range(agent_image().shape[0] - PATCH + 1)
    with Pool(processes, initializer=_init) as pool:
        table = pd.DataFrame([f for chunk in pool.map(_row_features, rows) for f in chunk])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(PATH, index=False)
    print(f"Saved {PATH.relative_to(ROOT)} ({len(table)} windows)")


if __name__ == "__main__":
    main()
