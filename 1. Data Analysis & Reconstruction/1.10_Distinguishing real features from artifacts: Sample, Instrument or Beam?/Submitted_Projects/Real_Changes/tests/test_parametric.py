"""The named transformation of one frame onto another (origin/parametric.py): uv run pytest tests/test_parametric.py"""
import numpy as np
from scipy.ndimage import gaussian_filter

from origin.parametric import _one_way

CFG = dict(patch_px=10, parametric_iterations=300)
NOISE = 1e-6


def texture(seed=0, n=112):
    t = gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), 1.2, mode="wrap")
    return 1 + 0.1 * t / t.std()


def test_identical_frames_match_with_identity():
    frame = texture()
    unexplained, _, named = _one_way(frame, frame, np.zeros(2), np.zeros(2), 2.0, NOISE, CFG)
    assert unexplained < 0.01
    assert abs(named["contrast"] - 1) < 0.02
    assert abs(named["dx"]) < 0.05 and abs(named["dy"]) < 0.05


def test_known_blur_is_found():
    frame = texture()
    blurred = gaussian_filter(frame, 1.5, mode="wrap")
    unexplained, _, named = _one_way(frame, blurred, np.zeros(2), np.zeros(2), 2.0, NOISE, CFG)
    assert unexplained < 0.02
    assert named["blur"] > 0.8 * named["contrast"]
    assert abs(named["blur_radius"] - 1.5) < 0.2
