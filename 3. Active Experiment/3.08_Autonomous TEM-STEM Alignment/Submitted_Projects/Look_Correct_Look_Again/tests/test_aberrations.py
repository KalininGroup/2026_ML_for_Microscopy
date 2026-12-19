"""Smoke tests for the aberration conventions and the score replica (no simulator)."""

import numpy as np
import pytest

from tem_align.aberrations import (
    FOLD,
    Aberrations,
    phase_error,
    ronch_score,
    sample_prior,
    to_polar,
    to_vector,
)

pytestmark = pytest.mark.smoke
LAMBDA_PM = 2.5079  # 200 kV


@pytest.mark.parametrize("name", list(FOLD))
def test_vector_polar_roundtrip(name):
    fold = FOLD[name]
    magnitude, angle = to_polar(to_vector(7.5, 0.4 * 360 / fold, fold), fold)
    assert magnitude == pytest.approx(7.5)
    assert angle == pytest.approx(0.4 * 360 / fold)


def test_polar_of_zero_vector_is_zero_magnitude():
    assert to_polar(np.zeros(2), 3)[0] == 0.0


def test_hidden_values_from_the_simulator_match_its_polar_form():
    # reveal() of corrector-ronch seed 1 at the pinned commit: "mis" vectors and "terms" polar.
    mis = {"df": 2.1, "C3": 58.98, "A1": [-22.24, 112.34], "B2": [-290.8, -1564],
           "A2": [1141.3, -37.1], "A3": [-6.812, 0.481]}
    ab = Aberrations.from_hidden(mis)
    assert to_polar(np.array(ab.a1_nm), 2) == pytest.approx((114.52, 50.60), abs=0.01)
    assert to_polar(np.array(ab.b2_nm), 1) == pytest.approx((1590.8, 259.47), abs=0.05)
    assert to_polar(np.array(ab.a2_nm), 3) == pytest.approx((1141.9, 119.38), abs=0.05)
    assert to_polar(np.array(ab.a3_um), 4) == pytest.approx((6.829, 43.99), abs=0.01)


def test_negated_misalignment_cancels_through_the_knobs():
    ab = sample_prior(np.random.default_rng(3))
    defocus, kwargs = (-ab).knobs()
    knob = Aberrations(
        c1_nm=defocus,
        c3_um=kwargs["Cs_um"],
        a1_nm=tuple(to_vector(*kwargs["A1"], 2)),
        b2_nm=tuple(to_vector(*kwargs["B2"], 1)),
        a2_nm=tuple(to_vector(*kwargs["A2"], 3)),
        a3_um=tuple(to_vector(*kwargs["A3"], 4)),
    )
    assert np.allclose((knob + ab).as_array(), 0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("ab", "expected"),
    [  # single residual terms scored by the simulator (scripts/oracle_tolerance.py)
        (Aberrations(c1_nm=1.0), 1.44),
        (Aberrations(a1_nm=(1.0, 0.0)), 1.44),
        (Aberrations(b2_nm=(10.0, 0.0)), 0.86),
        (Aberrations(a2_nm=(50.0, 0.0)), 1.44),
        (Aberrations(c3_um=1.0), 0.65),
        (Aberrations(a3_um=(1.0, 0.0)), 0.65),
    ],
)
def test_phase_error_matches_simulator_values(ab, expected):
    assert phase_error(ab, LAMBDA_PM) == pytest.approx(expected, abs=0.006)


def test_phase_error_of_perfect_optics_is_zero():
    assert phase_error(Aberrations(), LAMBDA_PM) == 0.0


def test_ronch_score_plateau_and_falloff():
    assert ronch_score(0.0) == 100 and ronch_score(1.0) == 100
    assert ronch_score(2.87) == 68 and ronch_score(5.74) == 8  # simulator values


def test_prior_stays_inside_the_task_ranges():
    rng = np.random.default_rng(0)
    for _ in range(200):
        ab = sample_prior(rng)
        assert 2 <= abs(ab.c1_nm) <= 40 and 6 <= abs(ab.c3_um) <= 60
        assert 8 <= np.hypot(*ab.a1_nm) <= 118
        assert 120 <= np.hypot(*ab.b2_nm) <= 2520 and 120 <= np.hypot(*ab.a2_nm) <= 2520
        assert np.hypot(*ab.a3_um) <= 15


def test_from_array_rejects_wrong_length():
    with pytest.raises(ValueError):
        Aberrations.from_array(np.zeros(9))
