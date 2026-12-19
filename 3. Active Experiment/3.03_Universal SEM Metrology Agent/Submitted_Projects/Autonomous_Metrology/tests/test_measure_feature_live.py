"""measure_feature's good flag on live-like frames (plausible.py), with synthetic frames and the live numbers.

The dict inputs below are the frame-function outputs recorded on the scored live runs of 2026-12-17 (replayed offline
from runs/live-traces): they pin which readings the rules accept and reject. The last test replays a few recorded
frames themselves and skips when that archive is not on this machine.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from microscopy import challenges
from microscopy.measure import bands, feature, generic, plausible

RNG = np.random.default_rng(7)
# the recorded archive (git-ignored runs/); LIVE_TRACES overrides, e.g. from a worktree
LIVE = Path(os.environ.get("LIVE_TRACES", Path(__file__).resolve().parents[1] / "runs/live-traces")) / "live-2026-12-17"


def spec(cid):
    return challenges.spec(cid)


def ro_at(mag, tilt=0.0):
    return {"mag": mag, "pixel": 0.127 / mag / 1024, "stage": {"tilt": tilt}}


def streaky(img, rows_frac=0.08, gain=0.3):
    """Live-like scan streaks: bursts of 2-3 rows with extra gain above a black level."""
    out = img.astype(float).copy()
    black = float(np.percentile(out, 1))
    for y in RNG.choice(out.shape[0] - 3, int(rows_frac * out.shape[0] / 2.5), replace=False):
        n = int(RNG.integers(2, 4))
        out[y:y + n] = black + (out[y:y + n] - black) * (1 + gain)
    return np.clip(out, 0, 65535)


def lines(period=80.0, duty=0.4, horizontal=False):
    x = np.arange(1024.0)
    prof = ((x % period) < duty * period).astype(float)
    img = np.tile(prof, (768, 1))
    img = ndimage.gaussian_filter(img * 30000 + 8000, 1.5) + RNG.normal(0, 400, img.shape)
    if horizontal:
        img = np.tile(img[0, :768][:, None], (1, 1024)) + RNG.normal(0, 400, (768, 1024))
    return np.clip(img, 0, 65535)


# ---- orientation ----------------------------------------------------------------------------------------------------

def test_horizontal_lines_are_refused_not_rotated():
    m = feature.measure_feature(streaky(lines(horizontal=True)), ro_at(2500), spec("um-mems-gap"))
    assert not m.details["good"] and math.isnan(m.value)
    assert "not upright" in m.details["reject_reason"] and "srot" in m.details["reject_reason"]


def test_orientation_is_not_checked_for_lattices_or_discs():
    assert plausible.line_tilt_deg(lines(horizontal=True), "um-lens-pillar-diameter") is None
    assert plausible.line_tilt_deg(lines(horizontal=True), "um-asic-pad") is None
    phi = plausible.line_tilt_deg(streaky(lines()), "um-asic-m4-width")
    assert phi is not None and abs(phi) < 1  # streaks do not turn upright lines into horizontal ones


# ---- generic fallback -------------------------------------------------------------------------------------------------

def test_generic_gives_no_value_for_streak_scale_runs():
    img = streaky(np.full((768, 1024), 20000.0) + RNG.normal(0, 300, (768, 1024)), rows_frac=0.2, gain=0.5)
    g = generic.measure_feature(img, ro_at(1000), spec("um-asic-pad"))
    assert math.isnan(g.value) and "no_value" in g.details


def test_dedicated_failure_says_so_and_is_not_good():
    img = streaky(np.full((768, 1024), 20000.0) + RNG.normal(0, 300, (768, 1024)), rows_frac=0.2, gain=0.5)
    m = feature.measure_feature(img, ro_at(1000), spec("um-asic-pad"))
    assert not m.details["good"] and math.isnan(m.value)
    assert "frame method failed" in m.details["reject_reason"]


# ---- tilt comes from the readout's stage --------------------------------------------------------------------------

def test_tilt_height_reads_the_stage_tilt(monkeypatch):
    monkeypatch.setattr(bands, "sidewall_frame", lambda img, px: {"ok": True, "band_px": 200.0, "n_bands": 2,
                                                                  "spread": 0.0, "W_px": 200.0, "sigma_px": 2.0})
    img = np.zeros((768, 1024))
    v, *_ = feature._frame_value("um-tilt-height", img, ro_at(2500, tilt=0.9), 1e-8)
    assert v == pytest.approx(200 * 1e-8 / math.sin(0.9))
    v, *_, det = feature._frame_value("um-tilt-height", img, {"mag": 2500, "pixel": 1e-8}, 1e-8)
    assert math.isnan(v) and det["why"] == "stage tilt unknown"


# ---- rules on the recorded live readings --------------------------------------------------------------------------

GAP_2500 = {"width_px": 54.46, "gap_px": 31.09, "gap_wide_px": 171.9, "width_spread": 0.0016, "sigma_px": 1.75,
            "W_px": 31.09}  # um-mems-gap, 2500x: 1.5416 um, scored CORRECT
GAP_6350 = {"width_px": 6.90, "gap_px": 125.55, "gap_wide_px": 256.7, "width_spread": 0.187, "sigma_px": 2.68,
            "W_px": 125.55}  # 6350x: 2.45 um, wrong (the "fingers" are the edge rims)
WIDTH_800 = {"width_px": 31.39, "gap_px": 7.75, "gap_wide_px": 32.56, "width_spread": 0.0046, "sigma_px": 0.63,
             "W_px": 31.39}  # um-mems-width, 800x: 4.81 um, wrong


def px(mag):
    return 0.127 / mag / 1024


def test_correct_gap_reading_stays_good_with_and_without_context():
    v = GAP_2500["gap_px"] * px(2500)
    assert plausible.check("um-mems-gap", v, 0.0, GAP_2500, px(2500), 0.03) == []
    ctx = {"value": None, "confidence": 0.0, "debug": {"P": 15.41e-6}}
    assert plausible.check("um-mems-gap", v, 0.0, GAP_2500, px(2500), 0.03, ctx) == []


def test_comb_period_must_match_the_scripted_stage():
    v = GAP_2500["gap_px"] * px(2500)
    r = plausible.check("um-mems-gap", v, 0.0, GAP_2500, px(2500), 0.03, {"debug": {"P": 7.7e-6}})
    assert any("comb period" in q for q in r)
    # comb.solve_comb's placeholder period (pitch frame failed) is not a measurement: no cross-check
    assert plausible.check("um-mems-gap", v, 0.0, GAP_2500, px(2500), 0.03, {"debug": {"P": 12e-6}}) == []


def test_rim_fingers_at_6350x_are_rejected():
    r = plausible.check("um-mems-gap", GAP_6350["gap_px"] * px(6350), 0.0, GAP_6350, px(6350), 0.03)
    assert any("finger widths disagree" in q for q in r)


def test_finger_width_at_800x_is_undersampled():
    r = plausible.check("um-mems-width", WIDTH_800["width_px"] * px(800), 0.0046, WIDTH_800, px(800), 0.02)
    assert any("rim" in q for q in r) and any("too few pixels" in q for q in r)
    w2500 = {**GAP_2500, "W_px": GAP_2500["width_px"]}  # the same function's finger width at 2500x: 2.70 um
    assert plausible.check("um-mems-width", w2500["width_px"] * px(2500), 0.0016, w2500, px(2500), 0.02) == []


def test_pillar_lattice_must_be_the_scripted_one():
    det = {"period_px": 171.6, "d_px": 102.5, "W_px": 102.5, "sigma_px": 5.0}  # 26983x live frame, sigma lowered
    p = px(26983)
    assert plausible.check("um-lens-pillar-diameter", 102.5 * p, math.nan, det, p, 0.03) == []
    r = plausible.check("um-lens-pillar-diameter", 102.5 * p, math.nan, det, p, 0.03, {"debug": {"P0": 321.7e-9}})
    assert any("lattice period" in q for q in r)
    blurred = {**det, "sigma_px": 8.0}  # as recorded: the half-rim fit at its bound
    r = plausible.check("um-lens-pillar-diameter", 102.5 * p, math.nan, blurred, p, 0.03)
    assert any("blurred" in q for q in r) and any("bound" in q for q in r)


def test_pillar_filling_its_cell_is_rejected():
    # sandbox 15 um view: d 34 px in a 38 px cell read 497 nm (truth 236.6 nm); at 15581x 30 px in 70 px read 240 nm
    p = px(8467)
    full = {"period_px": 38.17, "d_px": 33.95, "W_px": 33.95, "sigma_px": 1.39}
    assert any("cell boundary" in q for q in plausible.check("um-lens-pillar-diameter", 33.95 * p, math.nan, full,
                                                              p, 0.03))
    p = px(15581)
    ok = {"period_px": 70.19, "d_px": 30.14, "W_px": 30.14, "sigma_px": 2.62}
    assert plausible.check("um-lens-pillar-diameter", 30.14 * p, math.nan, ok, p, 0.03) == []


def test_track_needs_the_scripted_band_identity():
    det = {"W_px": 51.2, "sigma_px": 0.48}  # um-asic-m4 at 7938x: 800 nm, wrong; scripted 4th band 654 nm
    p = px(7938)
    v = 51.2 * p
    assert any("identity unknown" in q for q in plausible.check("um-asic-m4-width", v, math.nan, det, p, 0.02))
    r = plausible.check("um-asic-m4-width", v, math.nan, det, p, 0.02, {"debug": {"W0": 654e-9, "identified": True}})
    assert any("another track" in q for q in r)
    assert plausible.check("um-asic-m4-width", v, math.nan, det, p, 0.02,
                           {"debug": {"W0": 790e-9, "identified": True}}) == []
    assert plausible.check("um-asic-m4-width", v, math.nan, det, p, 0.02,
                           {"debug": {"W0": 790e-9, "identified": False}}) != []


def test_cladding_bands_of_equal_level_cannot_be_told_apart():
    det = {"oxide_px": 117.7, "nitride_px": 69.3, "W_px": 69.3, "sigma_px": 3.0, "level_ratio": 0.953}
    r = plausible.check("um-pic-cladding", 1.6996, math.nan, det, px(2200), 0.04)
    assert any("same level" in q for q in r)
    assert plausible.check("um-pic-cladding", 1.6996, math.nan, {**det, "level_ratio": 0.6}, px(2200), 0.04) == []


def test_duty_must_lie_between_zero_and_one():
    det = {"width_px": 60.0, "width_spread": 0.0, "sigma_px": 1.0, "W_px": 60.0, "P_px": 50.0}
    assert any("(0, 1)" in q for q in plausible.check("um-pic-grating-duty", 1.2, 0.0, det, 1e-8, 0.03))


def test_order_of_magnitude_guard():
    # a 0.4 um "bond pad" (the streak width submitted live) against a ~60 um pad
    assert any("plausible range" in q for q in plausible.check("um-asic-pad", 4.1e-7, 0.0, {}, 1e-7, 0.015))
    assert plausible.check("um-asic-pad", 60e-6, 0.0, {}, 1e-7, 0.015) == []


# ---- recorded frames (skipped without the live archive) -----------------------------------------------------------

@pytest.mark.skipif(not LIVE.exists(), reason="live trace archive not on this machine")
@pytest.mark.parametrize("run,frame,mag,cid,good", [
    ("20261217-145051-um-mems-gap-LIVE", "00074.png", 2500, "um-mems-gap", True),   # scored correct 1.5416 um
    ("20261217-145051-um-mems-gap-LIVE", "00069.png", 6350, "um-mems-gap", False),  # 2.45 um
    ("20261217-145051-um-mems-gap-LIVE", "00055.png", 2059.89, "um-mems-gap", False),  # srot 0
    ("20261217-151543-um-pic-cladding-LIVE", "00080.png", 2200, "um-pic-cladding", False),
])
def test_recorded_live_frames(run, frame, mag, cid, good):
    from PIL import Image

    p = LIVE / "runs" / run / "frames_raw" / frame
    if not p.exists():
        pytest.skip("frame not in the archive")
    img = np.asarray(Image.open(p), np.uint16)
    m = feature.measure_feature(img, ro_at(mag), spec(cid))
    assert bool(m.details["good"]) is good, m.details.get("reject_reason")


def test_comb_pitch_needs_the_four_edge_motif():
    good = {"P_px": 116.62, "P_acf_px": 116.62, "motif4_px": 0.08}  # live 1000x: 14.45 um, scored correct
    assert plausible.check("um-mems-pitch", 116.62 * px(1000.2), math.nan, good, px(1000.2), 0.01) == []
    bad = {"P_px": 45.29, "P_acf_px": 44.94, "motif4_px": 23.97}  # live 635x: 17.4 um
    assert any("4th edge" in q for q in plausible.check("um-mems-pitch", 45.29 * px(635), math.nan, bad, px(635),
                                                         0.01))
