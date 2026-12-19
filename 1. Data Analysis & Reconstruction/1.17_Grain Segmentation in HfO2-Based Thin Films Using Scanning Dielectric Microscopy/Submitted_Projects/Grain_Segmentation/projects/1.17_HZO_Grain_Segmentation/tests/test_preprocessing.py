import numpy as np
import pytest

from src.preprocessing import (
    gaussian_denoise,
    image_statistics,
    median_denoise,
    min_max_normalize,
    non_local_means_denoise,
    percentile_normalize,
    quality_indicators,
    z_score_normalize,
)


def test_normalization_preserves_source_and_output_shape() -> None:
    source = np.array([[0, 5], [10, 15]], dtype=np.uint8)
    original = source.copy()
    normalized = min_max_normalize(source)
    assert np.array_equal(source, original)
    assert normalized.shape == source.shape
    assert normalized.dtype == np.float32
    assert normalized.min() == 0 and normalized.max() == 1


def test_constant_images_are_safe_for_normalization() -> None:
    source = np.full((8, 8), 7, dtype=np.uint8)
    assert np.all(min_max_normalize(source) == 0)
    assert np.all(percentile_normalize(source) == 0)
    assert np.all(z_score_normalize(source) == 0)


def test_statistics_include_expected_raw_values() -> None:
    source = np.arange(16, dtype=np.uint8).reshape(4, 4)
    stats = image_statistics(source)
    assert stats["minimum"] == 0
    assert stats["maximum"] == 15
    assert stats["dynamic_range"] == 15
    assert stats["unique_intensity_levels"] == 16
    assert stats["interquartile_range"] == pytest.approx(7.5)


def test_filters_are_reproducible_and_non_destructive() -> None:
    source = np.arange(64, dtype=np.uint8).reshape(8, 8)
    original = source.copy()
    assert np.array_equal(gaussian_denoise(source, sigma=1), gaussian_denoise(source, sigma=1))
    assert median_denoise(source, size=3).shape == source.shape
    assert np.array_equal(non_local_means_denoise(source), non_local_means_denoise(source))
    assert np.array_equal(source, original)


def test_invalid_inputs_raise_clear_errors() -> None:
    with pytest.raises(ValueError):
        percentile_normalize(np.ones((3, 3)), low=99, high=1)
    with pytest.raises(ValueError):
        gaussian_denoise(np.ones((3, 3)), sigma=0)
    with pytest.raises(ValueError):
        quality_indicators(np.ones((3, 3)), border_width=2)
