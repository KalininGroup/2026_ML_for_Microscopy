"""The stripe ruler of ``um_tilt`` on synthetic profiles: two parallel faces whose depth is drawn in steps of 1/16 um
show the same pulse train, shifted by their height difference in units of Q cos(tilt)."""
import math

import numpy as np
import pytest

from semhunt.solvers import um_tilt as ut


def pulses(u, period, shift, amp=2000.0, base=20000.0):
    """A pulse per period (sharp rise, slow decay), as the server draws the stripes at low tilt."""
    ph = (u / period - shift) % 1.0
    return base + amp * np.exp(-4.0 * ph)


def scene(h, tilt, floor_len, rng, noise=60.0):
    """Profile across a wall of height h: striped top face above the top edge, bare wall, striped floor strip."""
    period = ut.Q_UM / math.tan(tilt)
    u = np.arange(-6.0, 6.0, 0.004)
    vt = -h * math.sin(tilt)
    shift = (h / (ut.Q_UM * math.cos(tilt))) % 1.0
    p = np.full(len(u), 26000.0)
    top, floor = u < vt, (u > 0) & (u < floor_len)
    p[top] = pulses(u[top], period, 0.37)
    p[floor] = pulses(u[floor], period, 0.37 + shift, amp=1500.0, base=18000.0)        # the lower face lags by the shift
    return u, p + rng.normal(0, noise, len(u)), period, vt, shift


@pytest.mark.parametrize("h,deg,floor_len", [(1.8, 30.0, 1.6), (2.9, 30.0, 1.1), (14.0, 5.25, 1.45), (12.3, 8.0, 1.2), (6.2, 11.75, 1.5)])
def test_shift_between_parallel_faces(h, deg, floor_len):
    tilt = math.radians(deg)
    u, p, period, vt, shift = scene(h, tilt, floor_len, np.random.default_rng(int(h * 10)))
    fo = ut.fold(u, p, vt - 0.3 - max(1.8, 6 * period), vt - 0.3, period)
    assert fo is not None and fo[1] > ut.FOLD_MIN
    fs = ut.fold_shift(u, p, 0.1, floor_len - 0.1, period, fo[0])
    assert fs is not None and fs[1] > ut.FIT_MIN
    assert abs(((fs[0] - shift + 0.5) % 1.0) - 0.5) < 0.02
    if floor_len - 0.2 >= 4 * period:                       # long windows: the fundamental's phase agrees
        a, b = ut.fringe(u, p, vt - 2.1, vt - 0.3, period), ut.fringe(u, p, 0.1, floor_len - 0.1, period)
        assert abs((((a[0] - b[0]) - shift + 0.5) % 1.0) - 0.5) < 0.02


def test_no_stripes_no_match():
    rng = np.random.default_rng(3)
    u = np.arange(-6.0, 6.0, 0.004)
    p = 20000.0 + rng.normal(0, 300.0, len(u))
    fo = ut.fold(u, p, -3.0, -1.0, 0.108)
    assert fo is None or fo[1] < ut.FOLD_MIN


def test_decode_takes_the_step_the_shifts_agree_on():
    for h, est in ((1.8, 1.97), (14.0, 14.19), (2.9, 2.75), (8.0, 8.16)):
        t1, t2 = ut.trench_tilts(est)
        obs = [((h / (ut.Q_UM * math.cos(t)) + e) % 1.0, t, 0.05) for t, e in ((t1, 0.03), (t2, -0.03))]
        d1 = ut.decode(est, obs[:1], 0.1, 1.0, 17.0, s_est=0.15)
        d2 = ut.decode(est, obs, 0.1, 1.0, 17.0, s_est=0.15)
        assert abs(d2["value"] - h) < 1e-9 and (not d1["sure"] or abs(d1["value"] - h) < 1e-9)
    # a shift that fits no step near the estimate is not called sure
    assert not ut.decode(2.0, [(0.5, math.radians(30.0), 0.04)], 0.1, 1.0, 17.0, s_est=0.15)["sure"]


def test_cladding_steps():
    for hc, hb in ((1.3, 0.5), (2.2, 0.4), (1.0, 0.45)):
        c = ut.on_step(hc + 0.06, (hc / (ut.Q_UM * math.cos(ut.TILT))) % 1.0, 0.1, 0.6, 2.8)
        b = ut.on_step(hb - 0.04, (hb / (ut.Q_UM * math.cos(ut.TILT))) % 1.0, 0.05, 0.25, 0.75)
        assert abs(c["value"] - hc) < 1e-9 and abs(b["value"] - hb) < 1e-9


def test_decode_free_needs_no_step():
    """Heights off the generator's steps, a poor estimate: two or three tilts settle them to a nanometer."""
    for h, est, tilts in ((1.8437, 1.99, (30.0, 10.0, 20.0)), (12.3171, 12.25, (30.0, 20.0, 45.0)), (1.4263, 1.37, (45.0, 30.0, 20.0)), (0.4319, 0.47, (45.0, 30.0))):
        obs = [((h / (ut.Q_UM * math.cos(math.radians(t))) + e) % 1.0, math.radians(t), 0.04) for t, e in zip(tilts, (0.02, -0.02, 0.01))]
        d = ut.decode_free(est, obs, 0.25, 17.0, s_est=0.15)
        assert abs(d["value"] - h) < 0.0025, (h, d)
    one = ut.decode_free(1.99, [((1.8437 / (ut.Q_UM * math.cos(math.radians(30.0)))) % 1.0, math.radians(30.0), 0.04)], 1.0, 17.0, s_est=0.15)
    assert not one["sure"]


def test_free_tilts_spread_as_far_as_the_view_allows():
    for h in (1.5, 2.0, 2.5, 3.0):
        tm = ut.trench_tilt_max(h)
        lo, hi = ut.trench_floor(h, tm)
        assert hi - lo >= ut.FLOOR_MIN_UM - 1e-9 and tm <= math.radians(45.0)
        assert ut.rival_cost(ut.free_tilts(tm)) > ut.rival_cost((math.radians(30.0), math.radians(10.0), math.radians(20.0)))
    for h in (2.0, 6.0, 15.0):
        tm = ut.window_tilt_max(h)
        assert ut.Q_UM / math.tan(tm) >= 5.0 * 124.02 / ut.window_mag(h, tm) - 1e-9
        assert ut.rival_cost(ut.free_tilts(tm, math.radians(8.0))) > 8.0


def test_a_line_whose_window_leaves_the_profile_is_not_reported_as_found():
    """The window follows the line; when a later step takes it past the end of the profile the result must say so
    (it used to come back marked ok and without a center, and the cladding task died on the missing key)."""
    from semhunt.solvers import um_tilt as ut
    x = np.arange(200, dtype=float)
    prof = 100.0 + 50.0 * np.exp(-0.5 * ((x - 192.0) / 6.0) ** 2)
    r = ut.line_center(prof, 170.0, 20.0, 5.0, 2.0)
    assert not r["ok"] or "c" in r
    assert not r["ok"]
