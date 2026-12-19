"""Challenge 3.11 scoring: misorientation precision near a zone axis, and full credit at 0 mrad."""
import math

import numpy as np
import pytest

za = pytest.importorskip("mlm3.zone_axis")


def _rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


@pytest.mark.parametrize("true_mrad", [0.0, 0.0445, 0.3, 1.0, 3.0])
def test_misorientation_from_rounded_orientation(true_mrad):
    """The twin's truth rounds orientations to 5 decimals; the angle must still be right to 0.01 mrad."""
    st = za.ms.material("MgO").structure
    rng = np.random.default_rng(int(true_mrad * 1e4))
    for _ in range(20):
        t = rng.uniform(0, 2 * math.pi)
        Rc = _rot([math.cos(t), math.sin(t), 0], true_mrad * 1e-3) @ _rot([0, 0, 1], rng.uniform(0, 2 * math.pi))
        mis, uvw = za.zone_misorientation(Rc.round(5), st, 0.0, 0.0)
        assert abs(mis - true_mrad) < 0.01 and sorted(map(abs, uvw)) == [0, 0, 1]


def test_zero_misorientation_full_credit():
    src = open(za.__file__).read()
    assert "(mis or 1e9)" not in src
