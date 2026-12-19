"""Tests for the literature TEM diameter protocol (measure.py / agent.py)."""
from dataclasses import replace
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solution"))

import agent
from measure import (Tube, background_texture_score, is_suspended, measure,
                     measure_profile, measure_protocol,
                     SUSPENDED_TEXTURE_THRESHOLD)
from physics import scherzer_defocus_nm
from validate_protocol import match


SCHERZER_80 = scherzer_defocus_nm(1.0, 80_000.0)
OPTICS = SimpleNamespace(magnification=85_000.0, exposure_s=1.5,
                         defocus_nm=SCHERZER_80, voltage_v=80_000.0, cs_mm=1.0)


def _synth_frame(angle=30.0, width=4.3, length=30.0, dx=0.15, seed=3,
                 fringe=1.5, fringe_off=0.5, bend=0.0, gap=0.0, texture=0.0):
    """Two dark walls with a bright Fresnel fringe outside each wall."""
    y, x = np.indices((192, 192), dtype=float) - 95.5
    a = np.deg2rad(angle)
    across = (y * np.cos(a) - x * np.sin(a)) * dx
    along = (x * np.cos(a) + y * np.sin(a)) * dx
    if bend:
        across = across - bend * np.sin(2 * np.pi * along / 14.0)
    walls = sum(np.exp(-0.5 * ((across - j * width / 2) / 0.18) ** 2)
                for j in (-1, 1))
    fringe_profile = np.exp(-0.5 * ((np.abs(across) - width / 2 - fringe_off) / 0.20) ** 2)
    window = 0.5 + 0.5 * np.tanh((length / 2 - np.abs(along)) / 0.4)
    if gap:
        window = window * (1.0 - (np.abs(along) < gap / 2))
    rng = np.random.default_rng(seed)
    image = 40.0 + rng.normal(0, 0.18, x.shape)
    if texture:
        image = image + gaussian_filter(rng.normal(0, 1, x.shape), 0.2 / dx) * texture
    return image - 2.0 * walls * window + 0.5 * fringe * fringe_profile * window


def _profile(seed=1):
    dx = 0.15
    x = np.arange(-8, 8, dx)
    walls = (np.exp(-0.5 * ((x - 2.0) / 0.18) ** 2)
             + np.exp(-0.5 * ((x + 2.0) / 0.18) ** 2))
    bright = np.exp(-0.5 * ((np.abs(x) - 2.5) / 0.2) ** 2)
    values = 2.0 * walls - 0.8 * bright + np.random.default_rng(seed).normal(0, 0.05, x.size)
    return values, dx


def test_measure_profile_inner_outer_and_fft():
    values, dx = _profile()
    result = measure_profile(values, dx, min_diameter_nm=0.5, max_diameter_nm=8.0)
    assert result is not None
    assert abs(result["inner_diameter_nm"] - 4.0) < 0.2
    assert abs(result["outer_diameter_nm"] - 4.48) < 0.35
    assert result["outer_diameter_nm"] > result["inner_diameter_nm"]
    assert result["left_px"] < result["right_px"]
    assert result["fft_ok"] is True
    assert abs(result["fft_diameter_nm"] - result["inner_diameter_nm"]) < 0.35


def test_measure_profile_hints_and_close_walls():
    values, dx = _profile()
    blind = measure_profile(values, dx, min_diameter_nm=0.5, max_diameter_nm=8.0)
    hinted = measure_profile(values, dx, left_hint_px=40, right_hint_px=67,
                             min_diameter_nm=0.5, max_diameter_nm=8.0)
    assert abs(hinted["inner_diameter_nm"] - blind["inner_diameter_nm"]) < 1e-6
    # Reversed hints fall back to the blind search rather than collapsing.
    reversed_hints = measure_profile(values, dx, left_hint_px=67, right_hint_px=40,
                                     min_diameter_nm=0.5, max_diameter_nm=8.0)
    assert abs(reversed_hints["inner_diameter_nm"] - blind["inner_diameter_nm"]) < 1e-6

    # Thin SWCNT at 170k: two walls only ~1.2 nm apart.
    dx_thin = 20e-6 / 170_000 * 1e9
    x = np.arange(-5, 5, dx_thin)
    walls = (np.exp(-0.5 * ((x - 0.6) / 0.16) ** 2)
             + np.exp(-0.5 * ((x + 0.6) / 0.16) ** 2))
    values = 2.0 * walls + np.random.default_rng(4).normal(0, 0.04, x.size)
    blind_close = measure_profile(values, dx_thin, min_diameter_nm=0.5,
                                  max_diameter_nm=8.0)
    hints = (int(round((-0.6 - x[0]) / dx_thin)),
             int(round((0.6 - x[0]) / dx_thin)))
    hinted_close = measure_profile(values, dx_thin, left_hint_px=hints[0],
                                   right_hint_px=hints[1],
                                   min_diameter_nm=0.5, max_diameter_nm=8.0)
    assert 1.05 < hinted_close["inner_diameter_nm"] < 1.35
    assert abs(hinted_close["inner_diameter_nm"] - blind_close["inner_diameter_nm"]) < 1e-6
    assert hinted_close["left_px"] < hinted_close["right_px"]
    assert hinted_close["fft_ok"] is True


def test_measure_profile_flags_fft_failure():
    values, dx = _profile()
    x = np.arange(-8, 8, dx)
    periodic = (np.exp(-0.5 * ((x - 2.0) / 0.18) ** 2)
                + np.exp(-0.5 * ((x + 2.0) / 0.18) ** 2)
                + 0.8 * np.cos(2 * np.pi * x / 1.5))
    result = measure_profile(periodic, dx, min_diameter_nm=0.5, max_diameter_nm=8.0)
    assert result is not None
    assert result["fft_ok"] is False
    assert result["fft_diameter_nm"] == 0.0


def test_measure_protocol_clean_straight_tube_and_fields():
    results = measure_protocol(_synth_frame(), 0.15, optics=OPTICS,
                               min_diameter_nm=0.5, max_diameter_nm=12.0)
    assert len(results) == 1
    tube = results[0]
    assert tube.protocol is True
    assert tube.straight is True and tube.fft_ok is True and tube.suspended is True
    assert abs(tube.inner_diameter_nm - 4.25) < 0.25
    assert abs(tube.diameter_nm - 4.82) < 0.25
    assert tube.diameter_nm >= tube.inner_diameter_nm
    assert tube.apparent_diameter_nm == tube.diameter_nm
    assert tube.physics_diameter_nm == tube.diameter_nm
    assert tube.visible_length_nm > 20.0
    assert tube.confidence > 0.9
    assert tube.pixel_nm == 0.15
    assert tube.magnification == 85_000.0
    assert tube.defocus_nm == SCHERZER_80
    assert tube.exposure_s == 1.5
    assert tube.background_ratio <= SUSPENDED_TEXTURE_THRESHOLD


def test_measure_protocol_rejects_blank_bent_and_broken_tubes():
    blank = 40.0 + np.random.default_rng(3).normal(0, 0.18, (192, 192))
    assert measure_protocol(blank, 0.15, min_diameter_nm=0.5, max_diameter_nm=12.0) == []
    assert measure_protocol(_synth_frame(bend=0.9), 0.15, min_diameter_nm=0.5,
                            max_diameter_nm=12.0) == []
    assert measure_protocol(_synth_frame(gap=10.0), 0.15, min_diameter_nm=0.5,
                            max_diameter_nm=12.0) == []


def test_measure_protocol_background_texture_checks():
    clean = measure_protocol(_synth_frame(), 0.15, min_diameter_nm=0.5,
                             max_diameter_nm=12.0,
                             require_suspended=True, require_fft=True)
    assert len(clean) == 1 and clean[0].suspended is True

    textured = measure_protocol(_synth_frame(texture=2.0), 0.15,
                                min_diameter_nm=0.5, max_diameter_nm=12.0)
    assert len(textured) == 1
    assert textured[0].suspended is False
    assert textured[0].background_ratio > SUSPENDED_TEXTURE_THRESHOLD
    assert measure_protocol(_synth_frame(texture=2.0), 0.15,
                            min_diameter_nm=0.5, max_diameter_nm=12.0,
                            require_suspended=True) == []


def test_background_texture_score_and_mask():
    rng = np.random.default_rng(12)
    white = 40.0 + rng.normal(0, 0.18, (192, 192))
    score_white = background_texture_score(white, 0.15)
    assert score_white <= SUSPENDED_TEXTURE_THRESHOLD
    assert is_suspended(white, 0.15)[0] is True

    texture = gaussian_filter(rng.normal(0, 1, (192, 192)), 0.2 / 0.15) * 2.0
    film = white.copy()
    film[:140] += texture[:140]
    score_film = background_texture_score(film, 0.15)
    assert score_film > SUSPENDED_TEXTURE_THRESHOLD
    assert is_suspended(film, 0.15) == (False, score_film)

    mask = np.ones((192, 192), dtype=bool)
    mask[:140] = False
    score_masked = background_texture_score(film, 0.15, mask=mask)
    assert score_masked < score_film
    assert is_suspended(film, 0.15, mask=mask)[0] is True


def test_legacy_tube_and_measure_keep_protocol_defaults():
    tube = Tube(4.0, 20.0, False, 0.9, 10.0, 10.0, 0.0)
    assert tube.protocol is False
    assert tube.inner_diameter_nm == 0.0
    assert tube.outer_minima_diameter_nm == 0.0
    assert tube.fft_diameter_nm == 0.0
    assert tube.straight is False and tube.suspended is False and tube.fft_ok is False

    results = measure(_synth_frame(), 0.15)
    assert results
    assert results[0].protocol is False
    assert results[0].inner_diameter_nm == 0.0


def test_agent_optics_use_scherzer_at_80_and_60_kv():
    thin_dist = np.linspace(0.5, 3.0, 101)
    balanced_dist = np.linspace(2.5, 5.5, 101)
    wide_dist = np.linspace(7.0, 10.0, 101)

    assert agent.choose_optics(thin_dist, False).magnification == agent.THIN.magnification
    assert agent.choose_optics(balanced_dist, False).magnification == agent.BALANCED.magnification
    assert agent.choose_optics(wide_dist, False).magnification == agent.WIDE.magnification
    assert agent.choose_optics(balanced_dist, True).magnification == agent.WIDE.magnification

    for voltage in (80_000.0, 60_000.0):
        optics = agent.choose_optics(thin_dist, False, voltage_v=voltage, cs_mm=1.0)
        assert abs(optics.defocus_nm - scherzer_defocus_nm(1.0, voltage)) < 1e-9
        assert optics.voltage_v == voltage
        assert optics.cs_mm == 1.0
    assert abs(scherzer_defocus_nm(1.0, 60_000.0) - SCHERZER_80) > 1.0

    legacy = agent.choose_optics(thin_dist, False, detector="legacy",
                                 voltage_v=60_000.0)
    assert legacy.magnification == agent.LEGACY_THIN.magnification
    assert legacy.defocus_nm == agent.LEGACY_THIN.defocus_nm
    assert legacy.voltage_v == 60_000.0
    legacy_wide = agent.choose_optics(wide_dist, False, detector="legacy")
    assert legacy_wide.magnification == agent.LEGACY_WIDE.magnification
    assert legacy_wide.defocus_nm == agent.LEGACY_WIDE.defocus_nm


def test_acquire_sets_ht_and_image_shift():
    class FakeScope:
        def __init__(self):
            self.calls = []

        def set(self, values):
            self.calls.append(("set", dict(values)))

        def move_to(self, x, y, dt=0.1):
            self.calls.append(("move_to", x, y, dt))

        def acquire(self, exposure_s):
            self.calls.append(("acquire", exposure_s))
            return "frame"

    scope = FakeScope()
    optics = replace(agent.THIN, voltage_v=60_000.0)
    frame = agent.acquire(scope, None, optics, offset=(3e-9, -4e-9))
    assert frame == "frame"
    sets = [c[1] for c in scope.calls if c[0] == "set"]
    assert sets[-1]["ht"] == 60_000.0
    assert sets[-1]["mag"] == optics.magnification
    assert sets[-1]["image.shift_x"] == 3e-9 and sets[-1]["image.shift_y"] == -4e-9
    assert scope.calls[-1] == ("acquire", optics.exposure_s)

    scope = FakeScope()
    agent.acquire(scope, (1e-6, 2e-7), optics)
    moves = [c for c in scope.calls if c[0] == "move_to"]
    assert moves == [("move_to", 1e-6, 2e-7, 0.1)]


def test_validate_protocol_match_geometry():
    center = np.array([0.0, 0.0])
    half = 5e-9
    pixel_nm = 0.1
    segments = [{
        "id": 7, "strand": 3, "bundle": 2, "walls": [(3, 3), (2, 2)],
        "a": [-4e-9, 0.0, 0.0], "b": [4e-9, 0.0, 0.0],
        "outer": 4e-9, "inner": 2e-9,
    }]
    # 100 px frame, pixel 0.1 nm: centre px (49.5, 49.5) -> specimen (0, 0).
    aligned = SimpleNamespace(x_px=49.5, y_px=49.5, angle_deg=0.0,
                              pixel_nm=pixel_nm)
    matched = match(aligned, center, half, segments)
    assert matched is not None
    assert matched["id"] == 7 and matched["strand"] == 3 and matched["bundle"] == 2
    assert matched["walls"] == 2
    assert matched["true_outer_nm"] == 4.0 and matched["true_inner_nm"] == 2.0
    assert matched["distance_nm"] < 0.05

    perpendicular = SimpleNamespace(x_px=49.5, y_px=49.5, angle_deg=90.0,
                                    pixel_nm=pixel_nm)
    assert match(perpendicular, center, half, segments) is None
    far = SimpleNamespace(x_px=49.5, y_px=9.5, angle_deg=0.0, pixel_nm=pixel_nm)
    assert match(far, center, half, segments) is None
