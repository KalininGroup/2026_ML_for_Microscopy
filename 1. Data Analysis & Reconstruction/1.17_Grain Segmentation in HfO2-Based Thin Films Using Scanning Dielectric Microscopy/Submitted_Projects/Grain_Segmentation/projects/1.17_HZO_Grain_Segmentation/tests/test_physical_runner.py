import numpy as np
import pytest

from src.segmentation.physical_runner import CHANNELS, NM_PER_PIXEL, to_uint8


def test_to_uint8_range_and_clipped_fraction():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(100, 100))
    img, clipped = to_uint8(v)
    assert img.dtype == np.uint8 and img.min() == 0 and img.max() == 255
    assert 0.0 < clipped <= 0.011


def test_to_uint8_is_monotonic_and_scale_invariant():
    v = np.linspace(-3, 5, 400).reshape(20, 20)
    a, _ = to_uint8(v)
    b, _ = to_uint8(2.5 * v + 7)
    assert np.array_equal(a, b)


def test_constant_image_rejected():
    with pytest.raises(ValueError):
        to_uint8(np.ones((8, 8)))


def test_nm_per_pixel_and_channels():
    assert NM_PER_PIXEL == pytest.approx(1.953125)
    assert len(CHANNELS) == 8 and sum(m == "PFM" for m, _ in CHANNELS.values()) == 4
