import numpy as np
from cascade_hunters.score import score

from cascade_sol.data.labels import GRID_POINTS, PARAMETER_NAMES
from cascade_sol.data.simulate import LEVEL_NAMES

ANSWER_COLUMNS = PARAMETER_NAMES + [f"{name}_sigma" for name in PARAMETER_NAMES]
_SMALLEST_PROBABILITY = 1e-12


def to_answers(probabilities: np.ndarray) -> list[dict[str, float]]:
    best_points = GRID_POINTS[probabilities.argmax(axis=1)]
    squared_distances = (GRID_POINTS - best_points[:, None]) ** 2
    sigmas = np.sqrt((probabilities[..., None] * squared_distances).sum(axis=1))
    rows = np.hstack([best_points, sigmas]).tolist()
    return [dict(zip(ANSWER_COLUMNS, row, strict=True)) for row in rows]


def evaluate(
    probabilities: np.ndarray, cascades: np.ndarray, levels: np.ndarray
) -> dict[str, float]:
    answers = dict(enumerate(to_answers(probabilities)))
    truths = dict(enumerate(map(_truth, cascades, levels)))
    result = score(answers, truths)

    metrics = {"score": result["overall"]}
    for level in LEVEL_NAMES:
        metrics[f"near_{level}"] = result[level]["near"]
        metrics[f"exact_{level}"] = result[level]["exact"]
    metrics["coverage"] = float(
        np.mean([result[level]["coverage_2sigma"] for level in LEVEL_NAMES])
    )
    metrics["nll"] = _negative_log_likelihood(probabilities, cascades)
    return metrics


def _truth(cascade: int, level: int) -> dict[str, float | str]:
    parameters = dict(zip(PARAMETER_NAMES, GRID_POINTS[cascade], strict=True))
    return parameters | {"level": LEVEL_NAMES[level]}


def _negative_log_likelihood(probabilities: np.ndarray, cascades: np.ndarray) -> float:
    probability_of_truth = probabilities[np.arange(len(cascades)), cascades]
    return float(-np.log(probability_of_truth + _SMALLEST_PROBABILITY).mean())
