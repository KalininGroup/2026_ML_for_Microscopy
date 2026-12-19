"""Small made-up series with a known cause: uv run pytest"""
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from origin.decide import decide
from origin.evidence import measure
from origin.frames import Series, move

CFG = tomllib.loads((Path(__file__).parents[1] / "config" / "config.toml").read_text())
CASE = dict(case="t", specimen="bio", dose_e_per_A2_per_s="0.1", frame_interval_s="2")
STAGE = np.array([[0, 0], [4.3, -2.1], [1.2, 5.4], [-3.7, 2.2], [2.5, 6.1]])


def texture(rng):
    t = gaussian_filter(rng.normal(size=(160, 160)), 1.6) - gaussian_filter(rng.normal(size=(160, 160)), 2.5)
    return 1 + 0.1 * t / t.std()


OPTICS_MISSED = pytest.mark.xfail(strict=True, reason="known weakness of the named-transformation fit: identity plus "
                                  "a negative blur imitates this change of contrast transfer, so it is explained away")


@pytest.mark.parametrize("cause, origin", [("none", "sample"), ("defect", "instrument"), ("drift", "instrument"),
                                           pytest.param("optics", "instrument", marks=OPTICS_MISSED),
                                           ("dose", "beam")])
def test_known_cause_is_named(cause, origin):
    rng = np.random.default_rng(3)
    specimen, other, frames = texture(rng), texture(rng), []
    for k, (x, y) in enumerate(STAGE):
        f = specimen + (0.12 * k * (other - 1) if cause == "dose" else 0)
        if cause == "optics" and k >= 2:
            # a clear change of contrast transfer; a step five times weaker is found but reported as "not sure"
            f = 1 + gaussian_filter(f - 1, 1.0) - gaussian_filter(f - 1, 2.5)
        extra = 3.0 * max(0, k - 1) if cause == "drift" else 0
        f = move(f, -x - extra, -y)[24:136, 24:136]
        if cause == "defect" and k >= 2:
            f[:, 60] *= 1.4
        frames.append(rng.poisson(5000 * np.clip(f, 0, None)) / 5000)
    s = Series("t", "bio", np.array(frames), STAGE, 0.1786, 1 / 5000)
    assert decide(measure(s, CFG), CASE, CFG)["origin"] == origin
