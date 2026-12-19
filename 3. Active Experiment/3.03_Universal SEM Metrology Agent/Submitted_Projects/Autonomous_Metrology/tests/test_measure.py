"""Measure: estimators on synthetic arrays with known answers, and solve() end to end on the fake microscope."""

import math

import numpy as np
import pytest
from scipy import ndimage

from microscopy import challenges, measure
from microscopy.harness import truth
from microscopy.instrument.fake import FakeInstrument
from microscopy.measure import asic, bands, comb, disc, duty, edges, lattice, opm, spiral

RNG = np.random.default_rng(0)


def _bars(period: float, duty: float, shape=(768, 1024), blur=1.5, noise=0.05, angle_deg=0.0) -> np.ndarray:
    yy, xx = np.indices(shape, dtype=float)
    u = xx * math.cos(math.radians(angle_deg)) + yy * math.sin(math.radians(angle_deg))
    img = ((u % period) < duty * period).astype(float)
    return ndimage.gaussian_filter(img, blur) + noise * RNG.standard_normal(shape)


def test_harmonic_period_picks_the_fundamental_not_a_harmonic():
    # unequal duty: the 2nd harmonic is strong, the period must still come out as P, not P/2
    img = _bars(40.0, 0.5, noise=0.02)
    img += 0.6 * _bars(20.0, 0.5, noise=0.0)  # strong P/2 component
    rows = np.stack([opm.sheared_profile(img[r:r + 32], 0.0) for r in range(0, 768 - 31, 32)])
    pc = opm.harmonic_period(rows, 8, 200)
    assert pc is not None
    assert abs(pc.period / 40.0 - 1) < 0.01


def test_comb_fit_recovers_period_from_two_edge_types():
    p = 37.3
    x = np.concatenate([np.arange(20) * p + 5.0, np.arange(20) * p + 5.0 + 0.45 * p])
    s = np.concatenate([np.ones(20), -np.ones(20)])
    o = np.argsort(x)
    # start 0.5 % off, as from the ACF estimate (its error on fake frames is < 0.1 %)
    fit = opm.comb_fit(x[o] + 0.1 * RNG.standard_normal(40), s[o], 37.1, max_types=4)
    assert fit is not None and abs(fit.period / p - 1) < 1e-3


def test_line_angle_then_refine_finds_tilt():
    img = _bars(30.0, 0.5, angle_deg=5.0)
    phi, snr = opm.line_angle(img, 6, 200)  # coarse: FFT-bin resolution
    assert snr > 8
    assert abs(abs(math.degrees(phi)) - 5.0) < 1.0
    phi = opm.refine_angle(img, phi, 30.0 / math.cos(phi))
    assert abs(abs(math.degrees(phi)) - 5.0) < 0.1


def test_lattice_period_on_square_dots():
    a = 31.7
    yy, xx = np.indices((768, 1024), dtype=float)
    dots = (np.hypot((xx % a) - a / 2, (yy % a) - a / 2) < 0.25 * a).astype(float)
    img = ndimage.gaussian_filter(dots, 1.2) + 0.05 * RNG.standard_normal(dots.shape)
    lat = lattice.measure_lattice(img, 8, 120)
    assert lat is not None
    assert abs(lat.a_x / a - 1) < 2e-3 and abs(lat.a_y / a - 1) < 2e-3


def test_disc_radius_with_edge_rim():
    r_true = 180.4
    yy, xx = np.indices((768, 1024), dtype=float)
    rr = np.hypot(xx - 515.3, yy - 380.8)
    # bright rim just inside the edge, as on live frames (main PR 12: "fake: draw the SEM edge rim inside features")
    img = (rr < r_true).astype(float) * (1 + 0.8 * np.exp(-0.5 * ((rr - (r_true - 1.5)) / 1.5) ** 2))
    img = ndimage.gaussian_filter(img, 1.5) + 0.03 * RNG.standard_normal(img.shape)
    d = disc.measure_disc(img)
    assert d is not None
    assert abs(d.r / r_true - 1) < 2e-3


@pytest.mark.parametrize("cid", ["um-mems-pitch", "um-pic-grating-pitch", "um-lens-period", "um-lens-diameter",
                                 "um-asic-pad", "um-asic-m4-width", "um-mems-width", "um-mems-gap",
                                 "um-pic-grating-duty", "um-pic-spiral-pitch", "um-lens-pillar-diameter",
                                 "um-pic-cladding"])
def test_solve_on_fake_target_within_tolerance(cid):
    inst = FakeInstrument.for_challenge(cid, 1)
    truth.make_aligned(inst)
    assert truth.go_to_target(inst, cid)
    res = measure.solve(inst, challenges.briefing(cid))
    want = truth.target(inst, cid)["value"]
    tol = challenges.spec_for(challenges.briefing(cid)).tolerance
    assert abs(res.answer["value"] / want - 1) < tol


def test_every_challenge_has_a_solver():
    ids = set(challenges.challenge_ids())
    assert len(ids) == 16 and ids == set(measure.SOLVERS)


def test_tilt_height_on_fake_target_within_tolerance():
    # seed 2: on seeds 1, 8 and 9 the fake draws every sidewall band's far end under the next finger (no answer)
    cid = "um-tilt-height"
    inst = FakeInstrument.for_challenge(cid, 2)
    truth.make_aligned(inst)
    assert truth.go_to_target(inst, cid)
    res = measure.solve(inst, challenges.briefing(cid))
    assert abs(res.answer["value"] / truth.target(inst, cid)["value"] - 1) < 0.03


def test_fit_box_recovers_width_through_blur_and_inside_rims():
    s = np.arange(0, 200, dtype=float)
    # blur 1 px: within 0.3 px; blur equal to the rim width: within 0.5 px. Blur 2x the rim width: rim and edge start to trade off (~1.5 %),
    # which is why solve_track sharpens when blur exceeds 2 x tolerance x width.
    for sig, lim in ((1.0, 0.3), (3.0, 0.5), (6.0, 0.02 * 60.8)):
        v = edges.box_model(s, 100.0, 300.0, 70.3, 131.1, sig, 0.6, 0.6, 3.0) + RNG.normal(0, 2.0, s.size)
        fit = edges.fit_box(s, v, 72.0, 128.0)
        assert fit.ok and abs(fit.width - 60.8) < lim


def test_square_pad_side_from_strip_fits():
    yy, xx = np.indices((768, 1024), dtype=float)
    side = 401.7
    d = np.maximum(np.abs(xx - 515.2), np.abs(yy - 380.6)) - side / 2
    img = np.clip(0.5 - d, 0, 1) * 30000 + 8000
    img = ndimage.gaussian_filter(img, 1.5) + RNG.normal(0, 300, img.shape)
    out = asic.pad_frame(img, 1e-7)
    assert out["ok"] and abs(out["side_px"] / side - 1) < 2e-3


def test_comb_frame_reads_width_and_narrow_gap():
    w, g1, g2 = 41.3, 33.7, 72.9  # px: finger, narrow gap, wide gap (alternating, as on the comb)
    x = np.arange(1024, dtype=float)
    prof = np.zeros_like(x)
    pos, k = 40.2, 0
    while pos + w < 1000:
        prof += np.clip(x - pos + 0.5, 0, 1) - np.clip(x - pos - w + 0.5, 0, 1)
        pos += w + (g1 if k % 2 == 0 else g2)
        k += 1
    img = np.tile(prof * 30000 + 8000, (768, 1))
    img = ndimage.gaussian_filter(img, 2.0) + RNG.normal(0, 300, img.shape)
    out = comb.comb_frame(img, 1e-7, "gap")
    assert out["ok"]
    assert abs(out["width_px"] / w - 1) < 5e-3
    assert abs(out["gap_px"] / g1 - 1) < 5e-3
    assert abs(out["gap_wide_px"] / g2 - 1) < 5e-3


def test_harmonic_cost_is_affine_in_sigma_squared():
    P, d = 44.3, 0.43
    x = np.arange(1024, dtype=float)
    sq = (((x / P) % 1) < d).astype(float) * 30000 + 8000
    costs = {s: duty.harmonic_cost(np.tile(ndimage.gaussian_filter1d(sq, s), (8, 1)), 1.0, P) for s in (2, 5, 8, 11)}
    slope = 2 * np.pi**2 / P**2  # d cost / d sigma^2 for a Gaussian blur
    for s in (5, 8, 11):
        assert abs((costs[s] - costs[2]) / (s**2 - 4) / slope - 1) < 0.05


def test_fit_halfrim_step_edge_through_blur():
    s = np.arange(0, 40, 0.25)
    for sig in (1.0, 3.0):
        v = edges.halfrim_step_model(s, 100.0, 300.0, 17.3, sig, 0.5, 3.0) + RNG.normal(0, 1.0, s.size)
        e, _, _, ok = edges.fit_halfrim_step(s, v, 16.0)
        assert ok and abs(e - 17.3) < 0.15


def test_cladding_frame_ratio_of_two_bands():
    x = np.arange(1024, dtype=float)
    box = lambda a, b: np.clip(x - a + 0.5, 0, 1) - np.clip(x - b + 0.5, 0, 1)
    prof = 0.6 * box(150.2, 520.7) + box(640.4, 761.9)  # oxide 370.5 px (dimmer), nitride 121.5 px
    img = ndimage.gaussian_filter(np.tile(prof * 30000 + 8000, (768, 1)), 2.0) + RNG.normal(0, 300, (768, 1024))
    out = bands.cladding_frame(img, 1e-8)
    assert out["ok"] and abs(out["ratio"] / (370.5 / 121.5) - 1) < 0.005


def test_spiral_frame_pitch_and_centre():
    yy, xx = np.mgrid[0:768, 0:1024].astype(float)
    cx, cy, p = 530.3, 371.7, 23.4
    r, th = np.hypot(xx - cx, yy - cy), np.arctan2(yy - cy, xx - cx)
    s = (r - p * th / (2 * np.pi)) % p
    img = 0.5 * (np.abs(s - p / 2) < p / 5)
    img = np.maximum(img, 0.8 * ((np.abs(yy - cy) < 40) & (np.abs(xx - cx) < 400)))
    img = ndimage.gaussian_filter(img * 30000 + 8000, 1.5) + RNG.normal(0, 300, img.shape)
    out = spiral.spiral_frame(img, 1e-7, 0.7 * p, 1.4 * p)
    assert out["ok"] and abs(out["P_px"] / p - 1) < 2e-3
    assert abs(out["centre_px"][0] - cx) < 2 and abs(out["centre_px"][1] - cy) < 2


@pytest.mark.parametrize("cid", ["um-mems-width", "um-pic-grating-duty", "um-asic-pad"])
def test_measure_feature_one_frame_at_the_solver_view(cid):
    """The agent tool reads a frame with the solver's own method: after solve(), one more frame agrees with truth."""
    inst = FakeInstrument.for_challenge(cid, 1)
    truth.make_aligned(inst)
    assert truth.go_to_target(inst, cid)
    measure.solve(inst, challenges.briefing(cid))
    img, ro = inst.acquire()
    spec = challenges.spec_for(challenges.briefing(cid))
    m = measure.measure_feature(img, ro, spec)
    assert abs(m.value / truth.target(inst, cid)["value"] - 1) < spec.tolerance
    assert set(m.to_dict()) >= {"value", "value_px", "n_samples", "spread", "method", "details"}


def test_lattice_rows_when_astigmatism_leaves_one_diagonal():
    """Blur along one diagonal leaves the (1,-1) peak strongest; the period must still be the row spacing.

    Sandbox metalens seed 1 read 394 nm (a / sqrt(2)) for 558.7 nm on such frames; this scene read 26.8 px for 38.
    """
    from scipy import ndimage

    a = 38.0
    y, x = np.mgrid[0:768, 0:1024].astype(float)
    dots = (np.hypot((x + 7.3) % a - a / 2, (y + 3.1) % a - a / 2) < 0.215 * a).astype(float)
    turned = ndimage.gaussian_filter(ndimage.rotate(dots, 45, reshape=True, order=1, mode="reflect"), (1.2, 16.0))
    back = ndimage.rotate(turned, -45, reshape=True, order=1, mode="reflect")
    r0, c0 = (back.shape[0] - 768) // 2, (back.shape[1] - 1024) // 2
    img = 20000 + 15000 * back[r0:r0 + 768, c0:c0 + 1024] + np.random.default_rng(0).normal(0, 1500, (768, 1024))
    lat = lattice.measure_lattice(img.astype(np.uint16), 5, 96)
    assert lat is not None
    assert abs(lat.a_x / a - 1) < 0.005 and abs(lat.a_y / a - 1) < 0.005
    assert any("diagonals" in n for n in lat.notes)


def test_duty_rimmed_teeth_reads_wall_to_wall():
    """Live-like teeth: plateau with a bright rim at each wall, trench with a shadow at each foot (seed-1 sandbox look).
    The tooth is wall to wall, not one rim."""
    rng = np.random.default_rng(3)
    P, d = 90.0, 0.55
    x = np.arange(1024) % P
    prof = np.where(x < d * P, 0.6, 0.35)
    prof = np.where((x < 5) | ((x > d * P - 5) & (x < d * P)), 1.0, prof)  # rims inside the tooth
    prof = np.where(((x >= d * P) & (x < d * P + 6)) | (x > P - 6), 0.1, prof)  # shadows inside the trench
    img = ndimage.gaussian_filter1d(np.tile(prof, (768, 1)), 2.0, axis=1) + rng.normal(0, 0.05, (768, 1024))
    f = duty.fold_duty_frame(img, 1e-8)
    assert f["ok"] and not f["lying"]
    assert f["duty"] == pytest.approx(d, rel=0.02)
    assert f["P_px"] == pytest.approx(P, rel=0.005)
    assert duty.fold_duty_frame(img.T, 1e-8)["duty"] == pytest.approx(d, rel=0.02)  # teeth lying: same reading
    assert duty.duty_frame(img, 1e-8)["duty"] == pytest.approx(d, rel=0.03)
