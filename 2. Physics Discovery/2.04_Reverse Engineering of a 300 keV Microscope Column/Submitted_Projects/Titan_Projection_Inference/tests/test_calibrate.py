"""Tests for the measurement-operator calibration."""
from __future__ import annotations

import numpy as np

import calibrate
import measure


def test_image_observables_uses_the_same_fast_operator_as_real_measurements(monkeypatch):
    captured = {}

    def fake_measure_lattice(image, pixel_size_m, *, ensemble=True):
        captured["ensemble"] = ensemble
        return {
            "ok": True,
            "flags": [],
            "period_m": 4e-4,
            "magnification": 800.0,
            "angle_deg": 12.0,
            "period_px": 7.0,
        }

    monkeypatch.setattr(measure, "beam_centroid", lambda image, pixel: {
        "beam_cam_m": [1e-6, -2e-6], "counts": 100.0,
    })
    monkeypatch.setattr(measure, "measure_lattice", fake_measure_lattice)
    monkeypatch.setattr(measure, "envelope_radius", lambda image, pixel, period: 5e-5)

    result = calibrate.image_observables(np.ones((16, 16)), 56e-6)

    assert captured["ensemble"] is False
    assert result is not None
    assert result["angle_deg"] == 12.0
    assert result["envelope_radius_m"] == 5e-5


def test_simulated_angles_use_the_real_90_degree_branch_convention():
    settings = [
        {"simulated": {"angle_deg": 40.0}},
        {"simulated": {"angle_deg": -50.0}},
    ]
    calibrate.unwrap_simulated_angles(settings)
    assert [item["simulated"]["angle_deg"] for item in settings] == [40.0, 40.0]


def test_simulated_near_branch_is_flagged_like_a_real_measurement():
    settings = [{"simulated": {"angle_deg": 41.0, "flags": []}}]
    calibrate.unwrap_simulated_angles(settings)
    assert "near_branch" in settings[0]["simulated"]["flags"]


def test_real_reference_controls_branch_when_first_simulation_is_missing():
    settings = [
        {"simulated": {"angle_deg": None}},
        {"simulated": {"angle_deg": -50.0}},
    ]
    calibrate.unwrap_simulated_angles(settings, reference_deg=40.0)
    assert settings[1]["simulated"]["angle_deg"] == 40.0


def test_missing_simulated_angles_are_skipped():
    settings = [
        {"simulated": {"angle_deg": 40.0}},
        {"simulated": {"angle_deg": None}},
        {"simulated": {"angle_deg": -50.0}},
    ]
    calibrate.unwrap_simulated_angles(settings)
    assert settings[0]["simulated"]["angle_deg"] == 40.0
    assert settings[1]["simulated"]["angle_deg"] is None
    assert settings[2]["simulated"]["angle_deg"] == 40.0
