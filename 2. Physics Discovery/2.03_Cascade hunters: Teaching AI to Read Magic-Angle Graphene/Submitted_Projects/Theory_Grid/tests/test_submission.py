import csv

import cascade_hunters as ch
import numpy as np
import torch

from cascade_sol.config import Config, EncoderConfig
from cascade_sol.data.labels import GRID_POINTS
from cascade_sol.posterior import build_model
from cascade_sol.scoring import evaluate, to_answers
from cascade_sol.submit import submit

CASCADE_COUNT = len(GRID_POINTS)


def _cascade_at(theta: float, eps: float, w0w1: float) -> int:
    matches = np.isclose(GRID_POINTS, [theta, eps, w0w1]).all(axis=1)
    return int(np.flatnonzero(matches)[0])


def test_certain_and_correct_probabilities_get_full_marks():
    cascades = np.arange(CASCADE_COUNT)
    levels = cascades % 3
    metrics = evaluate(np.eye(CASCADE_COUNT), cascades, levels)
    assert metrics["score"] == metrics["coverage"] == metrics["exact_hard"] == 1
    assert abs(metrics["nll"]) < 1e-9


def test_sigma_is_the_distance_to_the_other_candidate():
    probabilities = np.zeros((1, CASCADE_COUNT))
    probabilities[0, _cascade_at(1.04, 6, 0.8)] = 0.75
    probabilities[0, _cascade_at(1.06, 7, 0.8)] = 0.25
    (answer,) = to_answers(probabilities)
    assert (answer["theta"], answer["eps"], answer["w0w1"]) == (1.04, 6, 0.8)
    assert np.isclose(answer["theta_sigma"], np.sqrt(0.25) * 0.02)
    assert np.isclose(answer["eps_sigma"], np.sqrt(0.25) * 1)


def test_submission_has_one_finite_row_per_test_map(tmp_path):
    small_encoder = EncoderConfig(stage_channels=(8, 8), feature_count=16)
    config = Config(name="untrained", encoder=small_encoder)
    (tmp_path / "config.json").write_text(config.model_dump_json())
    torch.save(build_model(config).state_dict(), tmp_path / "model.pt")

    submit(tmp_path, tmp_path / "answers.csv")
    with (tmp_path / "answers.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    assert [row.pop("id") for row in rows] == ch.pseudo_ids("test")
    assert all(np.isfinite(float(value)) for row in rows for value in row.values())
