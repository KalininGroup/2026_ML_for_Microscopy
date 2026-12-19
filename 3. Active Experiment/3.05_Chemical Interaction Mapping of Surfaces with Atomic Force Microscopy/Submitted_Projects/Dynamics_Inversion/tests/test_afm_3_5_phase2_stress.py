# SPDX-License-Identifier: MIT
"""Toy unit tests for the section 4.2 stress truths. Analytic fixtures only.

No production seed, RNG-drawn truth, salt, fresh tile, real data or empirical CSV is used. The one
``python -I -B`` subprocess below fails closed on its noise-CSV guard before any truth is built.
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mic_agent import afm_3_5_phase2_eval as p2
from mic_agent import afm_3_5_phase2_stress as st
from mic_agent.afm_3_5_baseline import (
    A_TO_M,
    COPC_AMPLITUDE_PM,
    COPC_F0_HZ,
    COPC_K_N_PER_M,
    EV_PER_A_TO_N,
    PM_TO_A,
    BulkVdWModel,
    SyntheticTruth,
)

SRC = Path(__file__).resolve().parents[1] / "src"
AMP_A = COPC_AMPLITUDE_PM * PM_TO_A

# Hand-written analytic fixture: no RNG, values only within the documented generator ranges.
FIXTURE = SyntheticTruth(
    seed=900000,
    d0_ev=0.13,
    bg_amp=0.22,
    bg_phase_x=0.7,
    bg_phase_y=1.9,
    alpha_inv_a=0.80,
    z_eq0_a=-0.10,
    z_eq_mod_a=0.05,
    defect1_xy=(7.0, 12.0),
    defect1_amp_ev=0.065,
    defect2_xy=(13.0, 6.0),
    defect2_amp_ev=0.065,
    bulk_c0=5.0,
    bulk_cx=0.3,
    bulk_cy=-0.2,
    bulk_delta_a=4.7,
    bulk_p=1,
    i0_base_na=0.018,
    kappa_base_inv_a=1.75,
)

XY = [(1.0, 1.0), (7.0, 12.0), (13.0, 6.0), (9.95, 9.95), (18.9, 3.3)]
# Includes negative contact z reached by the quadrature (z_cmd = 0 minus A = 0.40 A) and far z.
Z = np.array([-0.40, -0.25, -0.10, 0.0, 0.15, 0.5, 1.0, 2.5, 6.0, 15.0, 29.0, 29.4])


def _stress(cond):
    return st.stress_truth(FIXTURE, cond)


def _numeric_force(truth, x, y, z, h=1e-5):
    up = truth.potentials_ev(x, y, z + h)[0]
    dn = truth.potentials_ev(x, y, z - h)[0]
    return -(up - dn) / (2.0 * h)


def _independent_df(truth, x, y, z, n=32):
    """32-point Gauss-Legendre in theta: df = -f0/(pi k A) int_0^pi F(z + A cos t) cos t dt."""
    t, w = np.polynomial.legendre.leggauss(n)
    theta = 0.5 * math.pi * (t + 1.0)
    w = 0.5 * math.pi * w
    zz = z[..., None] + AMP_A * np.cos(theta)
    f_n = truth.force_ev_per_a(np.full_like(zz, x), np.full_like(zz, y), zz) * EV_PER_A_TO_N
    integral = np.sum(w * f_n * np.cos(theta), axis=-1)
    return -COPC_F0_HZ * integral / (math.pi * COPC_K_N_PER_M * AMP_A * A_TO_M)


@pytest.mark.parametrize("cond", ["short_range_non_morse", "bulk_form_mismatch"])
def test_force_is_minus_du_dz_everywhere(cond):
    truth = _stress(cond)
    for x, y in XY:
        f_an = truth.force_ev_per_a(x, y, Z)
        f_num = _numeric_force(truth, x, y, Z)
        assert np.all(np.isfinite(f_an))
        np.testing.assert_allclose(f_an, f_num, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("cond", ["short_range_non_morse", "bulk_form_mismatch"])
def test_df_matches_independent_integration(cond):
    truth = _stress(cond)
    z_cmd = np.array([0.0, 0.1, 0.4, 1.0, 3.0, 10.0, 29.0])
    for x, y in XY:
        df = truth.df_eq_hz(x, y, z_cmd)
        ref = _independent_df(truth, x, y, z_cmd)
        np.testing.assert_allclose(df, ref, rtol=1e-6, atol=1e-9)
    # The stress truth genuinely changes the observable.
    assert not np.allclose(truth.df_eq_hz(9.95, 9.95, z_cmd), FIXTURE.df_eq_hz(9.95, 9.95, z_cmd))


@pytest.mark.parametrize("cond", ["short_range_non_morse", "bulk_form_mismatch"])
def test_far_zero_gauge(cond):
    truth = _stress(cond)
    for x, y in XY:
        for u in truth.potentials_ev(x, y, np.array([29.0]), z_far_a=29.0):
            assert abs(float(u[0])) < 1e-15
        u_s = truth.potentials_ev(x, y, Z, z_far_a=29.0)
        u_u = truth.potentials_ev(x, y, Z)
        for a, b in zip(u_s, u_u):
            shift = b - a
            np.testing.assert_allclose(shift, shift[0], rtol=0, atol=1e-14)  # z-constant offset only


def test_short_range_exact_well_depth_and_stationary_point():
    truth = _stress("short_range_non_morse")
    for x, y in XY:
        d = float(FIXTURE.apex_depth_ev(x, y))
        zeq = float(FIXTURE.z_eq_a(x, y))
        u_apex = float(truth.potentials_ev(x, y, zeq)[1])
        assert abs(u_apex - (-d)) <= 1e-14
        # Zero apex slope at z_eq: total force there is the bulk force alone.
        f_apex = float(truth.force_ev_per_a(x, y, zeq) - truth.bulk_model().force_ev_per_a(x, y, zeq))
        assert abs(f_apex) <= 1e-13
        zs = zeq + np.linspace(-0.3, 3.0, 4001)
        ua = truth.potentials_ev(x, y, zs)[1]
        assert np.min(ua) >= -d - 1e-14
        assert abs(zs[int(np.argmin(ua))] - zeq) <= 1e-3
    # Core bracket identities.
    assert st._core_bracket(np.array(st.R0_A)) == pytest.approx(-1.0, abs=1e-15)
    assert abs(float(st._core_bracket_deriv(np.array(st.R0_A)))) <= 1e-12
    # Bulk and current untouched.
    zz = np.array([0.0, 1.0, 10.0])
    np.testing.assert_array_equal(truth.potentials_ev(5.0, 5.0, zz)[2], FIXTURE.potentials_ev(5.0, 5.0, zz)[2])


def test_bulk_form_mismatch_exact_terms():
    truth = _stress("bulk_form_mismatch")
    exp_bulk = BulkVdWModel(p=2, c0=100.0, cx=100.0 * (0.3 / 5.0), cy=100.0 * (-0.2 / 5.0), delta_a=9.5)
    assert truth.bulk_model() == exp_bulk
    xs = np.linspace(0.0, 19.9, 41)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    v = truth.v_es_ev_a(gx, gy)
    v_ref = 0.30 * (1.0 + 0.50 * np.sin(2 * math.pi * gx / 18.0 + 0.7) * np.cos(2 * math.pi * gy / 18.0 + 1.9))
    np.testing.assert_allclose(v, v_ref, rtol=0, atol=1e-15)
    assert v.min() >= 0.15 - 1e-12 and v.max() <= 0.45 + 1e-12
    for x, y in XY:
        ut, ua, ub = truth.potentials_ev(x, y, Z, z_far_a=29.0)
        ves = 0.30 * (1.0 + 0.50 * math.sin(2 * math.pi * x / 18.0 + 0.7) * math.cos(2 * math.pi * y / 18.0 + 1.9))
        ref_b = exp_bulk.potential_ev(x, y, Z, z_far_a=29.0) - ves / (Z + 6.0) + ves / (29.0 + 6.0)
        np.testing.assert_allclose(ub, ref_b, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(ua, FIXTURE.potentials_ev(x, y, Z, z_far_a=29.0)[1])  # apex unchanged
        np.testing.assert_allclose(ut, ua + ub, rtol=0, atol=1e-15)


@pytest.mark.parametrize("cond", list(st.STRESS_CONDITIONS))
def test_truth_interface_and_inherited_current(cond):
    truth = _stress(cond)
    assert isinstance(truth, SyntheticTruth)
    for name in ("potentials_ev", "force_ev_per_a", "df_eq_hz", "current_eq_na", "apex_depth_ev", "z_eq_a"):
        assert callable(getattr(truth, name))
    assert type(truth).current_eq_na is SyntheticTruth.current_eq_na
    assert type(truth).df_eq_hz is SyntheticTruth.df_eq_hz
    for x, y in XY:
        np.testing.assert_array_equal(truth.current_eq_na(x, y, Z.clip(0)), FIXTURE.current_eq_na(x, y, Z.clip(0)))
        assert truth.apex_depth_ev(x, y) == FIXTURE.apex_depth_ev(x, y)
        assert truth.z_eq_a(x, y) == FIXTURE.z_eq_a(x, y)
    unchanged = {"seed", "d0_ev", "bg_phase_x", "bg_phase_y", "alpha_inv_a", "defect1_xy", "i0_base_na"}
    for f in unchanged:
        assert getattr(truth, f) == getattr(FIXTURE, f)
    if cond == "drift_lag":
        assert truth is FIXTURE


def test_stress_truth_rejects_bad_inputs():
    with pytest.raises(p2.GuardViolation):
        st.stress_truth(FIXTURE, "clean")
    with pytest.raises(p2.GuardViolation):
        st.stress_truth(_stress("short_range_non_morse"), "bulk_form_mismatch")
    with pytest.raises(p2.GuardViolation):
        st.stress_truth(dataclasses.replace(FIXTURE, bulk_p=2), "bulk_form_mismatch")
    with pytest.raises(ValueError):
        _stress("short_range_non_morse").potentials_ev(5.0, 5.0, -5.0)  # r <= 0 fails cleanly


def test_stress_twin_guards_fail_closed(monkeypatch):
    with pytest.raises(p2.GuardViolation, match="unsupported"):
        st.stress_twin(1, 2, "noisy", Path("x.csv"))
    with pytest.raises(p2.GuardViolation, match="integers"):
        st.stress_twin(True, 2, "drift_lag", Path("x.csv"))
    with pytest.raises(p2.GuardViolation, match="integers"):
        st.stress_twin(1, None, "drift_lag", Path("x.csv"))
    # pytest is not -I -B: refused before any file or truth is touched.
    assert not (sys.flags.isolated and sys.flags.dont_write_bytecode)
    with pytest.raises(p2.GuardViolation, match="-I -B"):
        st.stress_twin(1, 2, "short_range_non_morse", Path("x.csv"))
    # Missing or changed pins.
    bad = {k: dict(v) for k, v in p2.CONDITIONS.items()}
    bad["drift_lag"]["tau_z_s"] = 0.015
    monkeypatch.setattr(p2, "CONDITIONS", bad)
    with pytest.raises(p2.GuardViolation, match="pin"):
        st.stress_twin(1, 2, "drift_lag", Path("x.csv"))
    monkeypatch.setattr(p2, "CONDITIONS", {"clean": p2.CONDITIONS["clean"]})
    with pytest.raises(p2.GuardViolation, match="pin"):
        st.stress_twin(1, 2, "bulk_form_mismatch", Path("x.csv"))
    monkeypatch.undo()
    monkeypatch.setattr(p2, "NOISE_CSV_SHA256", "0" * 64)
    with pytest.raises(p2.GuardViolation, match="pin"):
        st.stress_twin(1, 2, "short_range_non_morse", Path("x.csv"))


def _fixture_csv(path: Path) -> Path:
    rows = ["level_type,z_a,noise_current_sigma_na,noise_df_sigma_hz"]
    for z in range(0, 31):
        rows.append(f"integer_angstrom,{float(z)},0.0002,0.03")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("cond", list(st.STRESS_CONDITIONS))
def test_stress_twin_wiring_with_fixture(monkeypatch, tmp_path, cond):
    """Wiring check with the fixture truth and a synthetic CSV; the real CSV and RNG truths are never used."""
    csv_path = _fixture_csv(tmp_path / "fixture_noise.csv")
    calls = []
    monkeypatch.setattr(st, "_require_isolated_interpreter", lambda: calls.append("iso"))
    monkeypatch.setattr(p2, "verify_noise_csv", lambda p: calls.append("csv") or Path(p))
    monkeypatch.setattr(st, "make_synthetic_truth", lambda s, bulk_p=1: calls.append(("truth", s, bulk_p)) or FIXTURE)
    twin, truth = st.stress_twin(900000, 900001, cond, csv_path)
    assert calls == ["iso", "csv", ("truth", 900000, 1)]
    assert twin._truth is truth
    assert twin._noise_seed == 900001
    assert twin.noise_source == "empirical_csv"
    assert twin.noise_scale == 1.0
    exp = p2.CONDITIONS[st.STRESS_BASE_CONDITION[cond]]
    assert twin.params.tau_z_s == exp["tau_z_s"]
    assert twin.drift_velocity == tuple(exp["drift"])
    if cond == "drift_lag":
        assert (twin.params.tau_z_s, twin.drift_velocity) == (0.030, (0.003, 0.0, 0.0))
        assert truth is FIXTURE
    else:
        assert (twin.params.tau_z_s, twin.drift_velocity) == (0.015, (0.0, 0.0, 0.0))
    obs = twin.reset()
    assert math.isfinite(obs.frequency_shift_hz) and math.isfinite(obs.current_na)


def test_stress_twin_wiring_rejects_fallback_noise(monkeypatch, tmp_path):
    monkeypatch.setattr(st, "_require_isolated_interpreter", lambda: None)
    monkeypatch.setattr(p2, "verify_noise_csv", lambda p: Path(p))
    monkeypatch.setattr(st, "make_synthetic_truth", lambda s, bulk_p=1: FIXTURE)
    with pytest.raises(p2.GuardViolation, match="empirical_csv"):
        st.stress_twin(900000, 900001, "short_range_non_morse", tmp_path / "absent.csv")


def test_isolated_subprocess_refuses_missing_and_wrong_csv(tmp_path):
    bad_csv = _fixture_csv(tmp_path / "wrong_hash.csv")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from pathlib import Path;"
        "from mic_agent import afm_3_5_phase2_stress as st, afm_3_5_phase2_eval as p2\n"
        "for arg in (None, Path(sys.argv[2])):\n"
        "    try:\n"
        "        st.stress_twin(900000, 900001, 'short_range_non_morse', arg)\n"
        "        print('BUILT'); sys.exit(1)\n"
        "    except p2.GuardViolation as e:\n"
        "        print('REFUSED', e)\n"
    )
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "HOME")}
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(SRC), str(bad_csv)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    lines = res.stdout.strip().splitlines()
    assert len(lines) == 2 and all(ln.startswith("REFUSED") for ln in lines)
    assert "no silent fallback" in lines[0] and "SHA-256 mismatch" in lines[1]
