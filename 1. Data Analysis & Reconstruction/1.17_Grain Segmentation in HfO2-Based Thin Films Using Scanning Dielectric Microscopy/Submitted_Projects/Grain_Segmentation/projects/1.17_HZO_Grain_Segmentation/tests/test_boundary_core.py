import numpy as np
import pytest

from src.segmentation.boundary_core import partition_pair


def _two_lobes():
    yy, xx = np.mgrid[:48, :64]
    return (
        np.exp(-((xx - 19) ** 2 + (yy - 24) ** 2) / 85)
        + np.exp(-((xx - 45) ** 2 + (yy - 24) ** 2) / 85)
    )


def test_boundary_partitions_cover_bright_and_dark_regions():
    image = _two_lobes()
    for candidate in (image, 1.0 - image):
        pair, relief, informative = partition_pair(candidate, sigma=1.5, depth=0.03)
        assert relief.shape == image.shape
        assert np.all(np.isfinite(relief))
        assert relief.max() > 0
        assert informative
        for labels in pair.values():
            assert labels.shape == image.shape
            assert labels.min() >= 1
            assert len(np.unique(labels)) >= 2
    positive = partition_pair(image, sigma=1.5, depth=0.03)
    inverse = partition_pair(1.0 - image, sigma=1.5, depth=0.03)
    np.testing.assert_allclose(positive[1], inverse[1], atol=1e-12)


def test_flat_field_returns_one_complete_uninformative_partition():
    pair, relief, informative = partition_pair(np.ones((9, 13)), sigma=1, depth=0.1)
    assert not informative
    assert not np.any(relief)
    for labels in pair.values():
        assert np.all(labels == 1)


@pytest.mark.parametrize("image", [np.empty((0, 3)), np.ones((3, 3, 1)), np.array([[np.nan]])])
def test_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        partition_pair(image, sigma=1, depth=0.1)


@pytest.mark.parametrize(("sigma", "depth"), [(0, 0.1), (-1, 0.1), (np.inf, 0.1), (1, 0), (1, 1.1), (1, np.nan)])
def test_rejects_invalid_parameters(sigma, depth):
    with pytest.raises(ValueError):
        partition_pair(np.eye(5), sigma=sigma, depth=depth)
