"""Test the scores on small masks with known answers."""

import numpy as np
import pytest

from metrics import segmentation_metrics


def band(rows: slice, cols: slice = slice(10, 90)) -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[rows, cols] = True
    return mask


def test_perfect_prediction():
    true = band(slice(40, 50))
    assert all(v == 1 for v in segmentation_metrics(true, true).values())


def test_empty_and_disjoint_predictions_score_zero():
    true = band(slice(40, 50))
    for pred in (np.zeros_like(true), band(slice(70, 80))):
        assert all(v == 0 for v in segmentation_metrics(pred, true).values())


def test_wider_band_lowers_dice_but_not_cldice():
    scores = segmentation_metrics(band(slice(35, 55)), band(slice(40, 50)))
    assert scores["dice"] == pytest.approx(2 / 3)
    assert scores["cldice"] > 0.9


def test_missing_half_halves_line_recall():
    scores = segmentation_metrics(band(slice(40, 50), slice(10, 50)), band(slice(40, 50)))
    assert scores["line_precision"] == 1
    assert scores["line_recall"] == pytest.approx(0.5, abs=0.05)
