"""LOOV validation and bonds metrics (exact fraction and MAE, as score.py)."""

from collections.abc import Callable

import numpy as np

MovieFeats = dict[str, object]


def metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Exact fraction and mean absolute error (score.py bonds convention)."""
    d = np.abs(pred - truth)
    return {"exact": float((d == 0).mean()), "mae": float(d.mean())}


def loov(
    movie_ids: list[str],
    feats_by_movie: dict[str, MovieFeats],
    make_model: Callable[[list[str]], object],
) -> dict[str, float]:
    """For each held-out movie: fit on the others and evaluate. Averages metrics.

    make_model(train_ids) returns an object with .predict(feats_val) -> np.ndarray.
    """
    per_fold = []
    for held in movie_ids:
        train = [m for m in movie_ids if m != held]
        model = make_model(train)
        val = feats_by_movie[held]
        pred = model.predict(val)
        truth = val["bonds"].to_numpy().astype(np.int64)
        per_fold.append(metrics(pred, truth))
    return {
        "exact": float(np.mean([f["exact"] for f in per_fold])),
        "mae": float(np.mean([f["mae"] for f in per_fold])),
    }
