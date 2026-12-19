import numpy as np
import pytest

from src.channel_analysis import analyze_channel_group, channel_correlation_matrix, pairwise_channel_metrics


def test_pairwise_metrics_detect_identical_pattern() -> None:
    image = np.arange(64, dtype=np.uint8).reshape(8, 8)
    metrics = pairwise_channel_metrics(image, image.copy())
    assert metrics["pearson_correlation"] == pytest.approx(1.0)
    assert metrics["edge_correlation"] == pytest.approx(1.0)
    assert metrics["estimated_shift_row_pixels"] == pytest.approx(0.0)
    assert metrics["estimated_shift_column_pixels"] == pytest.approx(0.0)


def test_pairwise_metrics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shapes differ"):
        pairwise_channel_metrics(np.ones((4, 4)), np.ones((5, 5)))


def test_group_analysis_and_matrix_cover_all_pairs() -> None:
    images = {"A": np.arange(16).reshape(4, 4), "B": np.arange(16).reshape(4, 4) * 2, "C": np.flipud(np.arange(16).reshape(4, 4))}
    result = analyze_channel_group(images, ["A", "B", "C"])
    matrix = channel_correlation_matrix(images, ["A", "B", "C"])
    assert len(result) == 3
    assert matrix.shape == (3, 3)
    assert matrix.loc["A", "B"] == pytest.approx(1.0)
