"""The test-lattice protocols (solvers/um_lens.py): their image analysis on synthetic frames."""
import math

import numpy as np
import pytest
from scipy.special import erf

from semhunt.solvers import um_lens as um


def _lattice(P, angle_deg, radius, ring=None, sigma=1.2, shape=(768, 1024), origin=(3.3, 7.9), noise=0.02, seed=0):
    """Discs (or rings of width ``ring``) of ``radius`` px on a square lattice of period P px turned by ``angle_deg``."""
    v, u = np.mgrid[:shape[0], :shape[1]].astype(float)
    a = math.radians(angle_deg)
    x = (u - origin[0]) * math.cos(a) + (v - origin[1]) * math.sin(a)
    y = -(u - origin[0]) * math.sin(a) + (v - origin[1]) * math.cos(a)
    r = P * np.hypot((x / P + 0.5) % 1.0 - 0.5, (y / P + 0.5) % 1.0 - 0.5)
    img = 0.5 * (1.0 - erf((r - radius) / (math.sqrt(2) * sigma)))
    if ring:
        img -= 0.5 * (1.0 - erf((r - (radius - ring)) / (math.sqrt(2) * sigma)))
    return 20000.0 + 20000.0 * (img + np.random.default_rng(seed).normal(0, noise, shape))


@pytest.mark.parametrize("P, angle", [(15.137, 3.0), (23.417, -2.2), (41.93, 3.0), (99.31, 0.7)])
def test_the_period_is_read_between_any_steps_and_at_any_small_rotation(P, angle):
    L = um.lattice2d(_lattice(P, angle, 0.27 * P), 12.0, 115.0)
    assert L["P"] == pytest.approx(P, rel=2e-4)
    assert L["P1"] == pytest.approx(L["P2"], rel=5e-4)
    assert math.degrees(L["angle"]) == pytest.approx(angle, abs=0.03)


def test_a_lattice_of_wide_rings_is_not_read_at_half_its_period():
    # a thin ring of radius 0.33 P: its fundamental (J0 near its zero) is far weaker than its second harmonic
    P = 40.0
    L = um.lattice2d(_lattice(P, 3.0, 0.33 * P, ring=3.0), 12.0, 48.0)
    assert L["P"] == pytest.approx(P, rel=5e-4) and L["divided"] >= 2


def test_the_pillar_is_found_when_the_fundamental_peaks_between_the_pillars():
    # a ring of mean radius 0.41 P (beyond the first zero of J0): the fundamental peaks in the gap between four rings
    P = 40.0
    img = _lattice(P, 3.0, 0.45 * P, ring=3.0)
    L = um.lattice2d(img, 12.0, 48.0)
    assert um.pillar_center(um.fold_cell(img, L)) == (0.5, 0.5)
    img = _lattice(P, 3.0, 0.25 * P)
    assert um.pillar_center(um.fold_cell(img, um.lattice2d(img, 12.0, 48.0))) == (0.0, 0.0)


def test_the_folded_profile_has_the_edge_of_a_disc_where_it_is():
    pix, P, R = 0.008, 47.37, 13.6                       # 8 nm pixel: period 0.379 um, radius 108.8 nm
    img = _lattice(P, 3.0, R, sigma=0.9)
    L = um.lattice2d(img, um.PITCH_UM[0] / pix, um.PITCH_UM[1] / pix)
    r, p, n = um.radial_profile(img, L, pix, um.pillar_center(um.fold_cell(img, L)))
    ft = um.edge_features(r, p)
    assert ft["x50"] == pytest.approx(R * pix * 1000.0, abs=0.5)                # half a nanometer: a sixteenth of a pixel
    assert ft["x25"] - ft["x75"] == pytest.approx(1.349 * math.hypot(0.9 * 8.0, 2.0), abs=1.0)     # blur and the 2 nm smoothing


def test_a_wide_fall_is_read_as_a_taper_and_a_sharp_one_is_not():
    def feat(x70, width):
        return {"x10": x70 + 1.2 * width, "x25": x70 + 0.6 * width, "x30": x70 + 0.5 * width, "x50": x70 + 0.25 * width, "x70": x70,
                "x75": x70 - 0.4 * width, "x90": x70 - 0.7 * width, "r_peak": x70 - 1.1 * width}
    rad, how = um.pillar_radius(feat(120.0, 7.0))
    assert how["taper_weight"] == 0.0 and rad == pytest.approx(120.0 + um.RAD_A + um.RAD_C / 120.0)
    rad, how = um.pillar_radius(feat(120.0, 14.0))
    assert how["taper_weight"] == 1.0 and how["ht_nm"] > 15.0 and rad == pytest.approx(how["tapered_nm"], abs=1e-3)
