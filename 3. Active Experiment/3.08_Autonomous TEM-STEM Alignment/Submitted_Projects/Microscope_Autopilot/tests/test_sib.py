"""Offline tests for the challenge-5 rules: synthetic frames only, no kit needed."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submissions"))

from sib_rules import classify, features, fshift  # noqa: E402


def _texture(size=112, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.random((size, size))
    img += 5 * rng.random((size // 14, size // 14)).repeat(14, 0).repeat(14, 1)[:size, :size]
    return img


def _series(texture, shifts_px, extra_shift_px=None, pixel_A=1.0):
    """5 frames: the stage moves by shifts_px; extra unlogged motion if given."""
    frames, stage = [], []
    x = y = 0.0
    for i, (dx, dy) in enumerate(shifts_px):
        x, y = x + dx, y + dy
        stage.append([x * pixel_A / 10, y * pixel_A / 10])
        sx, sy = x, y
        if extra_shift_px is not None and i >= 2:
            sx, sy = sx + extra_shift_px[0], sy + extra_shift_px[1]
        frames.append(fshift(texture, -sx, -sy))
    return np.stack(frames), np.array(stage, dtype=float)


def test_fshift_moves_content_and_residual_detects_unlogged_drift():
    tex = _texture()
    frames, stage = _series(tex, [(0.4, 0.2)] * 4)          # stage log tells the whole story
    x = features(frames, stage, 1.0)
    assert x["drift"] < 1.5 and x["spec_drop"] < 0.07
    frames, stage = _series(tex, [(0.4, 0.2)] * 4, extra_shift_px=(3.0, 0.0))
    assert features(frames, stage, 1.0)["drift"] >= 1.5


def test_sample_series_and_priors():
    flat = {"drift": 0.0, "hot_fixed": 0, "spec_drop": 0.0, "late_aniso": 0.0, "late_sharp": 0.0}
    assert classify(flat, "au", 40.0) == "sample"          # au never beam: no anomaly -> sample
    assert classify(flat, "mof", 0.3) == "beam"            # mof only occurs as beam
    assert classify(flat, "gr", 3000.0) == "beam"          # knock-on regime
    assert classify(flat, "bio", 2.0) == "beam"            # radiolysis regime
    assert classify(flat, "bio", 0.5) == "sample"


def test_instrument_signatures():
    flat = {"drift": 0.0, "hot_fixed": 0, "spec_drop": 0.0, "late_aniso": 0.0, "late_sharp": 0.0}
    assert classify({**flat, "drift": 3.0}, "si", 10.0) == "instrument"        # unlogged drift
    assert classify({**flat, "hot_fixed": 9}, "sto", 10.0) == "instrument"     # hot pixels
    assert classify({**flat, "spec_drop": 0.2}, "si", 10.0) == "instrument"    # CTF step
    assert classify({**flat, "late_aniso": 0.3}, "bio", 0.5) == "instrument"   # astig step, low dose
    assert classify({**flat, "late_sharp": 0.4}, "bio", 0.5) == "instrument"   # late focus step
    # a late sharpness step at radiolysis dose is called beam: dose rules first for bio
    assert classify({**flat, "late_sharp": 0.4}, "bio", 1.5) == "beam"
    # the frame 1->2 region-change jump is excluded (only frame-3-onward steps count)
    assert classify({**flat, "late_sharp": 0.24}, "bio", 0.5) == "sample"
