import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location(
    "robustness", os.path.join(os.path.dirname(__file__), "..", "scripts", "robustness.py"))
rob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rob)

IMG = (np.arange(64 * 64) % 256).astype(np.uint8).reshape(64, 64)


def test_unchanged_levels_return_the_image():
    for kind, levels, _, clean in rob.PERTURBATIONS:
        out = rob.perturb(IMG, kind, clean, np.random.default_rng(0))
        assert np.array_equal(out, IMG), kind


def test_every_level_keeps_dtype_and_size():
    for kind, levels, _, _ in rob.PERTURBATIONS:
        for level in levels:
            out = rob.perturb(IMG, kind, level, np.random.default_rng(0))
            assert out.dtype == np.uint8
            if kind == "magnification":
                assert out.shape == (round(64 * level),) * 2
            else:
                assert out.shape == IMG.shape


def test_noise_is_reproducible_and_grows_with_lower_dose():
    a = rob.perturb(IMG, "noise", 20, np.random.default_rng(0))
    b = rob.perturb(IMG, "noise", 20, np.random.default_rng(0))
    assert np.array_equal(a, b)
    err = lambda dose: np.abs(rob.perturb(IMG, "noise", dose, np.random.default_rng(1)).astype(float) - IMG).mean()
    assert err(5) > err(200)


def test_predict_back_restores_the_label_size():
    orig = rob.predict
    rob.predict = lambda model, cfg, image: (image > 127).astype(np.uint8)
    try:
        small = rob.perturb(IMG, "magnification", 0.5, None)
        assert rob.predict_back(None, None, small, IMG.shape).shape == IMG.shape
    finally:
        rob.predict = orig
