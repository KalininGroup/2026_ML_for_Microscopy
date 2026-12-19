"""The measurement protocols beyond the nine hunt tasks (solvers/metrology.py): their image analysis on synthetic frames."""
import math

import numpy as np
import pytest
from scipy import ndimage as ndi

from semhunt.scope import Frame
from semhunt.solvers import metrology as me


def test_period_of_a_two_finger_comb_is_the_pitch_and_not_its_half():
    pix, pitch, w, g1 = 0.83, 17.5, 3.3, 1.7                    # um: moving finger, small gap, fixed finger, large gap
    z = np.arange(2600) * pix / 10                              # drawn ten times finer, then averaged into pixels
    fine = np.zeros_like(z)
    for z0 in np.arange(5.0, 195.0, pitch):
        fine += ((z >= z0) & (z < z0 + w)) * 1.0 + ((z >= z0 + w + g1) & (z < z0 + 2 * w + g1)) * 1.0
    prof = ndi.gaussian_filter1d(fine.reshape(260, 10).mean(axis=1), 1.0) + np.random.default_rng(0).normal(0, 0.05, 260)
    P, q = me.period_of(prof, me.PITCH_UM[0] / pix, me.PITCH_UM[1] / pix)
    assert P * pix == pytest.approx(pitch, rel=2e-3) and q > 0.3


def test_the_steepest_point_of_an_edge_ignores_an_unequal_rim_and_shadow():
    x = np.arange(400, dtype=float)
    a, b = 120.3, 271.8
    prof = ((x > a) & (x < b)) * 1000.0 + 19000.0
    prof += 600.0 * np.exp(-np.clip(x - a, 0, None) / 6.0) * (x > a) * (x < b)       # bright rim inside the left edge only
    prof -= 150.0 * np.exp(-np.clip(b - x, 0, None) * -1 / 6.0) * (x >= b)           # a shadow outside the right edge
    prof = ndi.gaussian_filter1d(prof, 2.0)
    runs, lo, hi = me.runs_at_half_level(prof)
    assert len(runs) == 1
    w = me.steepest(prof, runs[0][1] + 0.5, False) - me.steepest(prof, runs[0][0] + 0.5, True)
    assert w == pytest.approx(b - a, abs=0.6)


def _spiral_frame(sp, turns, r0, htw=3.0, seed=0):
    """A 30 kV backscatter view of the buried double spiral under its nine-column heater (as the generator lays it
    out), with row-correlated noise."""
    pix = 127000.0 / 400.0 / 1024.0
    cx, cz = 10.0, -75.0
    f = Frame(np.zeros((768, 1024), np.float32), -me.SPIRAL_X, -me.SPIRAL_Z, pix, 400.0)
    v, u = np.mgrid[:768, :1024].astype(float)
    x, z = f.xz(u, v)
    r, th = np.hypot(x - cx, z - cz), np.arctan2(z - cz, x - cx)
    r_out = r0 + 2 * sp * turns
    un = (r - r0 - sp * th / math.pi) / sp
    line = np.exp(-0.5 * (((un + 0.5) % 1.0 - 0.5) * sp / 0.45) ** 2) * ((r > r0 - 0.5) & (r < r_out + 0.5))
    img = 24000.0 + 5000.0 * line
    ps = 2 * r_out / 9
    for k in range(9):
        col = (np.abs(x - (cx - r_out + (k + 0.5) * ps)) < htw / 2) & (np.abs(z - cz) < r_out + htw / 2)
        img[col] = 42000.0
    rng = np.random.default_rng(seed)
    img += ndi.gaussian_filter1d(rng.normal(0, 9000.0, img.shape), 2.0, axis=1)
    return Frame(img.astype(np.float32), f.sx, f.sy, pix, 400.0)


# the last two lie outside the generator's 3.0 to 4.5 um: a comb tried from 2.5 to 5.5 um read them as 4.8 and 3.1
@pytest.mark.parametrize("sp,turns,r0", [(3.5, 2, 70.0), (4.3, 2, 60.0), (3.1, 3, 80.0), (2.4, 3, 80.0), (6.2, 2, 55.0)])
def test_the_spiral_pitch_is_read_through_the_heater(sp, turns, r0):
    f = _spiral_frame(sp, turns, r0)
    h = me.heater_frame(f)
    assert h is not None and h["cx"] == pytest.approx(10.0, abs=0.6) and h["cz"] == pytest.approx(-75.0, abs=0.8)
    assert h["r_out"] == pytest.approx(r0 + 2 * sp * turns, rel=0.01)
    est = 3.75
    for _ in range(3):
        est, contrast, _ = me.spiral_comb(me.spiral_lanes(f, h, est))
    assert est == pytest.approx(sp, rel=0.03)                  # the noise here is about twice the page's


@pytest.mark.parametrize("period", [55.0, 96.3, 137.3, 211.0])
def test_the_fundamental_period_is_found_when_a_harmonic_is_stronger(period):
    """Teeth half a period wide with a bright rim on both edges: nearly all the power is at half the period. A search
    over a range that holds both must still return the period, wherever it lies in the range."""
    x = np.arange(4000, dtype=float)
    prof = np.zeros_like(x)
    for x0 in np.arange(20.0, 4000.0, period):
        prof += 1.0 * np.exp(-0.5 * ((x - x0) / 4.0) ** 2) + 0.75 * np.exp(-0.5 * ((x - x0 - 0.5 * period) / 4.0) ** 2)
    prof += np.random.default_rng(3).normal(0, 0.05, len(x))
    y = prof - prof.mean()
    X = np.arange(len(y))
    power = lambda P: abs((y * np.exp(-2j * np.pi * X / P)).sum())
    assert power(period / 2) > 3 * power(period)                # the harmonic is the stronger line
    P, q = me.fundamental_period(prof, 30.0, 300.0)
    assert P == pytest.approx(period, rel=0.003)


def test_the_grating_profile_finds_the_slab_and_its_teeth():
    pix, pitch = 0.0414, 0.93
    img = 9000.0 + np.random.default_rng(1).normal(0, 2500.0, (768, 1024))
    x = (np.arange(1024) - 200) * pix                              # the slab starts at column 200
    teeth = 14000.0 + 700.0 * (((x - 1.0) % pitch) < 0.5 * pitch) * (x > 1.0) * (x < 1.0 + 22 * pitch)
    img[215:553, 200:] = teeth[200:] + np.random.default_rng(2).normal(0, 2500.0, (338, 824))
    f = Frame(img.astype(np.float32), 507.0, 0.0, pix, 3000.0)
    g = me.grating_profile(f)
    assert g is not None and abs(g["edge"] - 200) <= 3 and g["height_um"] == pytest.approx(14.0, abs=0.5)
    a = g["edge"] + int(round(1.0 / pix))
    y = g["prof"][a:a + int(21.5 * pitch / pix)]
    P, q = me.period_of(y - ndi.gaussian_filter1d(y, 30.0), me.GC_PITCH_UM[0] / pix, me.GC_PITCH_UM[1] / pix, harmonics=3)
    assert P * pix == pytest.approx(pitch, rel=3e-3)


def test_a_fit_that_closes_the_pillar_top_gives_the_wall_from_the_base_radius():
    import math
    from semhunt.solvers import cone
    # an ordinary pillar: the fitted angle stands
    assert cone.drawn_wall_deg(0.150, 8.0) == (8.0, False)
    # local specimen 40004: top radius 6 nm, wall 9.1 degrees, base radius 102 nm. The fit slid to (37 nm, 12.35 deg),
    # the same base radius with the top closed; the wall of that pointed pillar is within 3 % of the true one
    deg, pointed = cone.drawn_wall_deg(0.037, 12.35)
    assert pointed and abs(deg / 9.1 - 1) < 0.03
    # the true parameters themselves are left alone
    assert cone.drawn_wall_deg(0.054, 9.1) == (9.1, False)
