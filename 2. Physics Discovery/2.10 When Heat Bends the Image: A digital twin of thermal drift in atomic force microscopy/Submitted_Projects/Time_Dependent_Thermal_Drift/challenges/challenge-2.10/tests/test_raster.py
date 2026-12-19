"""Timed raster trajectory, distortion formula, phase-shift recovery and units."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from thermal_drift.raster import (
    RasterGeometry,
    build_scan,
    image_metrics,
    inject_uniform_shift,
    phase_correlation_shift,
)
from thermal_drift.surface import SurfaceReference
from thermal_drift.validation import validate_synthetic_injection


@pytest.fixture(scope="module")
def surface_light(scan_cfg_light) -> SurfaceReference:
    return SurfaceReference.from_scan_config(scan_cfg_light)


@pytest.fixture(scope="module")
def geometry_light(scan_cfg_light) -> RasterGeometry:
    return RasterGeometry.from_config(scan_cfg_light)


def test_timed_raster_trajectory_definition(scan_cfg_light, geometry_light):
    g = geometry_light
    assert (g.nx, g.ny) == (128, 128)
    assert g.fov_x_um == 4.0 and g.fov_y_um == 4.0
    assert np.isclose(g.line_time_s, 128 * 0.002 + 0.004)
    assert np.isclose(g.line_time_s, 0.260)
    assert np.isclose(g.total_scan_time_s, 128 * 0.260)
    assert np.isclose(g.total_scan_time_s, 33.28)
    assert np.isclose(g.t_end_s, 110.0 + 33.28)
    t = g.t_pixel_s
    assert t.shape == (128, 128)
    # Explicit timestamp formula: pixel-dwell centre.
    i = np.arange(128)[:, None]
    j = np.arange(128)[None, :]
    expected = 110.0 + i * g.line_time_s + (j + 0.5) * g.pixel_dwell_s
    assert np.allclose(t, expected, atol=1e-12)
    assert np.isclose(t[0, 0], 110.001)
    assert np.isclose(t[-1, -1], 110.0 + 127 * 0.260 + 127.5 * 0.002)
    # Row-major acquisition: times are non-decreasing, dwell constant along a line,
    # and the return jump equals dwell + flyback (half a dwell at each end).
    flat = t.ravel()
    assert np.all(np.diff(flat) > 0)
    assert np.allclose(np.diff(t[0, :]), 0.002, atol=1e-12)
    jumps = t[1:, 0] - t[:-1, -1]
    assert np.allclose(jumps, g.pixel_dwell_s + g.flyback_s, atol=1e-12)
    assert np.isclose(g.x_um[0], 0.0) and np.isclose(g.x_um[-1], 4.0)
    assert np.isclose(g.y_um[0], 0.0) and np.isclose(g.y_um[-1], 4.0)
    # Trace-only scope: unsupported modes fail loudly.
    bad = copy.deepcopy(scan_cfg_light)
    bad["timing"]["mode"] = "trace_and_retrace"
    with pytest.raises(ValueError):
        RasterGeometry.from_config(bad)


def test_zero_drift_reconstruction_equals_reference(scan_cfg_light, surface_light, geometry_light):
    """Zero drift and zero height offset reproduce the reference map exactly."""
    shape = (geometry_light.ny, geometry_light.nx)
    scan = build_scan(
        surface_light, geometry_light,
        np.zeros(shape), np.zeros(shape), np.zeros(shape),
    )
    assert scan.ref_nm.shape == shape and scan.distorted_nm.shape == shape
    assert np.max(np.abs(scan.distorted_nm - scan.ref_nm)) < 1e-9
    assert np.max(np.abs(scan.difference_nm)) < 1e-9
    assert scan.metrics["image_rmse_nm"] < 1e-9
    assert abs(scan.metrics["image_mean_bias_nm"]) < 1e-9
    assert abs(scan.metrics["recovered_dx_px"]) < 1e-9
    assert abs(scan.metrics["recovered_dy_px"]) < 1e-9


def test_reference_surface_is_deterministic_and_bounded(scan_cfg_light, surface_light):
    surf2 = SurfaceReference.from_scan_config(scan_cfg_light)
    assert np.array_equal(surface_light.z_ext_nm, surf2.z_ext_nm)
    X, Y = np.meshgrid(np.linspace(0, 4, 33), np.linspace(0, 4, 33))
    assert np.allclose(surface_light.sample(X, Y), surf2.sample(X, Y), atol=1e-12)
    # Physical-ish synthetic topography: tens of nm range, finite everywhere.
    z = surface_light.sample(X, Y)
    assert np.all(np.isfinite(z))
    assert 50.0 < float(np.ptp(z)) < 200.0
    # Queries outside the extended interpolation grid raise instead of silently extrapolating.
    with pytest.raises(ValueError):
        surface_light.sample(np.array([20.0]), np.array([2.0]))


def test_distortion_formula_sign_and_native_units(scan_cfg_light, surface_light, geometry_light):
    """z_dist(x,y) = z_ref(x - dx, y - dy) + dz, with positive lateral drift shifting +x/+y."""
    shape = (geometry_light.ny, geometry_light.nx)
    dx = np.full(shape, +0.10)   # um
    dy = np.full(shape, -0.05)   # um
    dz = np.full(shape, +22.0)   # nm
    scan = build_scan(surface_light, geometry_light, dx, dy, dz)
    X, Y = np.meshgrid(geometry_light.x_um, geometry_light.y_um)
    expected = surface_light.sample(X - dx, Y - dy) + dz
    assert np.allclose(scan.distorted_nm, expected, atol=1e-10)
    assert np.allclose(scan.difference_nm, scan.distorted_nm - scan.ref_nm)
    # Contrast with sampling at +dx, +dy: our convention is the apparent-coordinate one.
    wrong_sign = surface_light.sample(X + dx, Y + dy) + dz
    assert not np.allclose(scan.distorted_nm, wrong_sign, atol=1.0)
    # Image metrics are finite and unit-consistent.
    m = scan.metrics
    assert np.isclose(m["image_mean_bias_nm"], float(np.mean(scan.difference_nm)))
    assert np.isclose(m["image_rmse_nm"], float(np.sqrt(np.mean(scan.difference_nm ** 2))))
    assert np.isclose(m["image_nrmse_std"], m["image_rmse_nm"] / float(np.std(scan.ref_nm)))
    assert np.isclose(m["recovered_dx_um"], m["recovered_dx_px"] * geometry_light.pixel_pitch_x_um)
    assert np.isclose(m["recovered_dy_um"], m["recovered_dy_px"] * geometry_light.pixel_pitch_y_um)
    assert np.isclose(geometry_light.pixel_pitch_x_um, 4.0 / 127.0)
    assert "recovered_dx_px" in m and "phase_correlation_peak" in m


def test_known_shift_and_offset_injection_recovery_with_sign(scan_cfg_light, surface_light, geometry_light):
    """Known uniform injection is recovered with stated sign and tolerance."""
    val = validate_synthetic_injection(
        scan_cfg_light, shift_x_px=3.5, shift_y_px=-2.0, offset_nm=18.0,
        tolerance_px=0.35, tolerance_nm=0.05,
    )
    assert val["pass"] is True, val
    assert abs(val["error_dx_px"]) <= val["tolerance_px"]
    assert abs(val["error_dy_px"]) <= val["tolerance_px"]
    assert abs(val["error_offset_nm"]) <= val["tolerance_nm"]
    # Sign: +x injection is recovered positive, negative y injection negative.
    assert val["recovered_dx_px"] > 0
    assert val["recovered_dy_px"] < 0

    # Opposite signs on a second independent injection (+offset -> -offset).
    neg = inject_uniform_shift(surface_light, geometry_light, -4.0, +2.5, -25.0)
    base = inject_uniform_shift(surface_light, geometry_light, -4.0, +2.5, 0.0)
    m = neg.metrics
    assert m["recovered_dx_px"] < 0 and m["recovered_dy_px"] > 0
    assert abs(m["recovered_dx_px"] - (-4.0)) <= 0.40
    assert abs(m["recovered_dy_px"] - 2.5) <= 0.40
    recovered_offset = float(np.mean(neg.distorted_nm - base.distorted_nm))
    assert np.isclose(recovered_offset, -25.0, atol=1e-9)
    # A pure vertical offset raises/lowers the mean apparent height monotonically.
    pos = inject_uniform_shift(surface_light, geometry_light, 0.0, 0.0, +30.0)
    assert np.isclose(pos.metrics["image_mean_bias_nm"], 30.0, atol=1e-9)
    assert abs(pos.metrics["recovered_dx_px"]) < 1e-9 and abs(pos.metrics["recovered_dy_px"]) < 1e-9


def test_phase_correlation_self_shift_is_zero(surface_light, geometry_light):
    scan = inject_uniform_shift(surface_light, geometry_light, 0.0, 0.0, 0.0)
    pc = phase_correlation_shift(scan.ref_nm, scan.distorted_nm)
    assert abs(pc["dx_px"]) < 1e-9 and abs(pc["dy_px"]) < 1e-9
    m = image_metrics(scan.ref_nm, scan.distorted_nm)
    assert m["image_rmse_nm"] < 1e-9
    assert abs(m["recovered_dx_px"]) < 1e-9 and abs(m["recovered_dy_px"]) < 1e-9


def test_drift_outside_reference_margin_raises(geometry_light, surface_light):
    shape = (geometry_light.ny, geometry_light.nx)
    dx = np.full(shape, 10.0)  # far outside the 2.5 um extended margin
    dy = np.zeros(shape)
    dz = np.zeros(shape)
    with pytest.raises(ValueError, match="outside the extended reference domain"):
        build_scan(surface_light, geometry_light, dx, dy, dz)
