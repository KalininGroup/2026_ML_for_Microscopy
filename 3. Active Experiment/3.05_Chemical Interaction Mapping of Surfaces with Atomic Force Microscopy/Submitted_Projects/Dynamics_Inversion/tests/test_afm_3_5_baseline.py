# SPDX-License-Identifier: MIT
"""Unit, physics parity, isolation, dwell-accounting, and H2 gate tests for Challenge 3.5."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mic_agent.afm_3_5_baseline import (
    ANCHOR_XYZ,
    COPC_AMPLITUDE_PM,
    COPC_F0_HZ,
    COPC_K_N_PER_M,
    H2_NRMSE_GATE,
    BulkVdWModel,
    ProbeDynamicsParams,
    ProbeMeasurement,
    SyntheticAFMTwin,
    assert_zero_test_overlap,
    bare_substrate_subtraction_summary,
    candidate_mesh_43,
    coarse_stage1_sites,
    deconvolve_sequence_dynamics,
    descending_cubic_z_levels,
    forward_df_from_force,
    inflection_point_diagnostic,
    interstitial_test_centers,
    invert_sader_jarvis,
    invert_tikhonov_matrix,
    is_in_test_or_guard,
    make_schedule_from_sites,
    make_synthetic_truth,
    predict_stage_z_trajectory,
    random_16_sites,
    run_synthetic_episode,
    select_coarse_to_fine_stage2_sites,
    settle_first_order,
    simulate_probe_step,
    uniform_4x4_sites,
    verify_dwell_ledger,
)


def test_zero_overlap_with_reserved_interstitial_test_tiles() -> None:
    """All candidate mesh nodes and sampling strategies must avoid the 16 test+guard tiles."""
    mesh = candidate_mesh_43()
    gx, gy = np.meshgrid(mesh, mesh, indexing="ij")
    all_mesh = np.column_stack([gx.ravel(), gy.ravel()])
    min_dist = assert_zero_test_overlap(all_mesh)
    assert min_dist > 0.20  # 0.2131 A nominal half-step > 0.10 A exclusion radius

    assert_zero_test_overlap(uniform_4x4_sites())
    assert_zero_test_overlap(coarse_stage1_sites())
    for seed in range(5):
        assert_zero_test_overlap(random_16_sites(seed, n_sites=16))

    # Guard MUST fail loudly if a point falls inside a reserved test+guard box
    centers = interstitial_test_centers()
    assert len(centers) == 16
    assert is_in_test_or_guard(centers[0, 0], centers[0, 1]) is True
    assert is_in_test_or_guard(centers[0, 0] + 0.09, centers[0, 1] - 0.09) is True
    with pytest.raises(ValueError, match="overlap"):
        assert_zero_test_overlap([(float(centers[0, 0]), float(centers[0, 1]))])


def test_cubic_z_levels_and_exact_dwell_ledger() -> None:
    """Descending cubic Z schedule and dwell ledger must enforce 256 x 50 ms = 12.8 s + 1 reset."""
    zl = descending_cubic_z_levels()
    assert len(zl) == 16
    assert math.isclose(zl[0], 29.0, abs_tol=1e-12)
    assert math.isclose(zl[-1], 0.1, abs_tol=1e-12)
    assert all(zl[i] > zl[i + 1] for i in range(15))
    # Dense toward contact: first step > 5 A, last step < 0.02 A
    assert (zl[0] - zl[1]) > 5.0
    assert (zl[-2] - zl[-1]) < 0.02

    obs = [
        ProbeMeasurement(0, 0.0, 0.0, *ANCHOR_XYZ, 0.0, -0.02, 40.0, 0.0),
        *[
            ProbeMeasurement(i + 1, (i + 1) * 0.05, 0.05, 1.0, 1.0, zl[i % 16], 0.0, -1.0, 40.0, 0.0)
            for i in range(256)
        ],
    ]
    ledger = verify_dwell_ledger(obs)
    assert ledger["ledger_ok"] is True
    assert ledger["total_acquisitions"] == 257
    assert ledger["paid_steps"] == 256
    assert abs(float(ledger["sim_dwell_s"]) - 12.8) <= 1e-9

    # Perturbed dwell must fail ledger_ok
    bad_obs = list(obs)
    bad_obs[-1] = ProbeMeasurement(256, 12.801, 0.051, 1.0, 1.0, 0.1, 0.0, -1.0, 40.0, 0.0)
    assert verify_dwell_ledger(bad_obs)["ledger_ok"] is False


def test_sign_and_unit_parity_sader_jarvis_and_tikhonov_on_analytical_morse_vdw() -> None:
    """Both classical inversion methods must match exact analytical Morse+vdW F(z) and U(z)."""
    d_ev, alpha, z_eq = 0.14, 0.72, 1.5
    c_bulk, delta_bulk = 3.5, 4.0

    def u_true(z: np.ndarray) -> np.ndarray:
        m = np.exp(-alpha * (z - z_eq))
        return d_ev * (m**2 - 2.0 * m) - c_bulk / (z + delta_bulk)

    def f_true(z: np.ndarray) -> np.ndarray:
        m = np.exp(-alpha * (z - z_eq))
        return 2.0 * alpha * d_ev * m * (m - 1.0) - c_bulk / (z + delta_bulk) ** 2

    z_samp = np.linspace(0.1, 29.0, 180)
    df_samp = forward_df_from_force(
        z_samp, f_true, k_n_per_m=COPC_K_N_PER_M, f0_hz=COPC_F0_HZ, amplitude_pm=COPC_AMPLITUDE_PM
    )
    # Physical sign checks: attractive tail gives df < 0; deep repulsive wall gives df > 0
    assert float(df_samp[z_samp >= 5.0].max()) < 0.0
    assert float(df_samp[0]) > 0.0

    z_eval = np.linspace(0.2, 29.0, 145)
    f_ref = f_true(z_eval)
    u_ref = u_true(z_eval) - u_true(np.array([z_eval[-1]]))[0]

    sj = invert_sader_jarvis(
        z_samp, df_samp, k_n_per_m=COPC_K_N_PER_M, f0_hz=COPC_F0_HZ, amplitude_pm=COPC_AMPLITUDE_PM,
        z_out_a=z_eval, z_convention="mean",
    )
    tik = invert_tikhonov_matrix(
        z_samp, df_samp, k_n_per_m=COPC_K_N_PER_M, f0_hz=COPC_F0_HZ, amplitude_pm=COPC_AMPLITUDE_PM,
        z_out_a=z_eval, lam=1e-2,
    )

    for res in (sj, tik):
        f_nrmse = float(np.sqrt(np.mean((res.force_ev_per_a - f_ref) ** 2)) / np.ptp(f_ref))
        u_nrmse = float(np.sqrt(np.mean((res.potential_ev - u_ref) ** 2)) / np.ptp(u_ref))
        assert f_nrmse < 0.02, f"{res.method} force NRMSE too high: {f_nrmse}"
        assert u_nrmse < 0.02, f"{res.method} potential NRMSE too high: {u_nrmse}"
        # Far-zero gauge & sign parity
        assert abs(float(res.potential_ev[-1])) < 1e-12
        assert float(np.min(res.potential_ev)) < -0.5  # Attractive well negative
        assert float(res.force_ev_per_a[0]) > 0.0      # Repulsive wall positive
        assert res.diagnostic.cantilever_stable is True
        assert res.diagnostic.force_bound_5nn_ok is True


def test_probe_dynamics_ode_parity_and_deconvolution_gain() -> None:
    """Fast exp-midpoint ODE must match RK45 solve_ivp and deconvolution must remove PLL/Z lag."""
    params = ProbeDynamicsParams()
    # Exact Z-settling check
    z_1 = settle_first_order(1.0, 3.0, 0.05, 0.015)
    assert math.isclose(z_1, 3.0 - 2.0 * math.exp(-0.05 / 0.015), rel_tol=1e-12)

    bulk = BulkVdWModel(p=1, c0=5.0, cx=0.0, cy=0.0, delta_a=4.5)
    df_fn = lambda z: bulk.df_hz(9.95, 9.95, z)

    u_rk, b_rk, z_rk, df_rk, a_rk, p_rk = simulate_probe_step(
        1.0 + 0j, float(df_fn(1.0)), 1.0, 3.0, 0.05, df_fn, params=params, method="rk45"
    )
    u_ex, b_ex, z_ex, df_ex, a_ex, p_ex = simulate_probe_step(
        1.0 + 0j, float(df_fn(1.0)), 1.0, 3.0, 0.05, df_fn, params=params, method="exp_midpoint", n_sub=40
    )
    assert math.isclose(z_rk, z_ex, abs_tol=1e-12)
    assert abs(df_rk - df_ex) < 1e-2
    assert abs(a_rk - a_ex) < 5e-2
    assert abs(p_rk - p_ex) < 5e-3

    # Full single-column clean dynamic sweep: deconvolution must sharply beat raw PLL readout
    truth = make_synthetic_truth(seed=3)
    twin = SyntheticAFMTwin(truth, params=params, noise_scale=0.0)
    obs = [twin.reset(*ANCHOR_XYZ)]
    for cmd in make_schedule_from_sites([(9.95, 9.95)]):
        obs.append(twin.measure(**cmd))

    cols_corr = deconvolve_sequence_dynamics(obs, params=params, correct_dynamics=True)
    cols_raw = deconvolve_sequence_dynamics(obs, params=params, correct_dynamics=False)
    z_act = predict_stage_z_trajectory(cols_corr[0].z_cmd_a, np.full(16, 0.05), z0=ANCHOR_XYZ[2], tau_z_s=params.tau_z_s)
    assert np.allclose(cols_corr[0].z_act_a, z_act, atol=1e-12)

    df_true_act = truth.df_eq_hz(9.95, 9.95, z_act)
    df_true_cmd = truth.df_eq_hz(9.95, 9.95, cols_raw[0].z_cmd_a)
    rmse_corr = float(np.sqrt(np.mean((cols_corr[0].df_eq_hz - df_true_act) ** 2)))
    rmse_raw = float(np.sqrt(np.mean((cols_raw[0].df_eq_hz - df_true_cmd) ** 2)))
    assert rmse_corr < 0.05
    assert rmse_corr < 0.20 * rmse_raw


def test_synthetic_control_h2_gate_and_adaptive_sampler_safety() -> None:
    """All three equal-dwell strategies must clear the H2 <= 0.20 gate on non-flat synthetic controls."""
    truth = make_synthetic_truth(seed=1, bulk_p=1)

    for strategy in ("uniform_4x4", "random_16", "coarse_to_fine_physics"):
        twin = SyntheticAFMTwin(truth, noise_scale=0.0)
        recon, ledger, scores = run_synthetic_episode(
            twin, strategy, strategy_seed=1, correct_dynamics=True, inversion_method="tikhonov"
        )
        assert ledger["ledger_ok"] is True
        assert ledger["total_acquisitions"] == 257
        assert abs(float(ledger["sim_dwell_s"]) - 12.8) <= 1e-6
        assert_zero_test_overlap([(c.x_a, c.y_a) for c in recon.columns])
        assert scores["total_nrmse"] <= H2_NRMSE_GATE
        assert scores["apex_nrmse"] <= H2_NRMSE_GATE
        assert scores["bulk_nrmse"] <= H2_NRMSE_GATE
        assert scores["h2_gate_pass"] is True
        assert scores["split_gate_pass"] is True

    # Confirm noisy synthetic control also passes H2 gate and bare-substrate subtraction returns finite values
    twin_noisy = SyntheticAFMTwin(truth, noise_scale=1.0)
    recon_n, ledger_n, scores_n = run_synthetic_episode(
        twin_noisy, "coarse_to_fine_physics", strategy_seed=1, correct_dynamics=True, inversion_method="sader_jarvis"
    )
    assert ledger_n["ledger_ok"] is True
    assert scores_n["h2_gate_pass"] is True
    bare = bare_substrate_subtraction_summary(recon_n.columns)
    assert math.isfinite(float(bare["deepest_molecule_minus_bare_u_ev"]))
    assert float(bare["deepest_molecule_minus_bare_u_ev"]) <= 0.0

    # Extra reset denied
    with pytest.raises(RuntimeError, match="Extra reset"):
        twin_noisy.reset(*ANCHOR_XYZ)


def test_stage2_adaptive_selector_deterministic_and_non_overlapping() -> None:
    """Coarse-to-fine Stage-2 selection must be deterministic, unique, and test-tile-free."""
    truth = make_synthetic_truth(seed=2)
    twin = SyntheticAFMTwin(truth, noise_scale=0.0)
    obs = [twin.reset(*ANCHOR_XYZ)]
    s1 = coarse_stage1_sites()
    for cmd in make_schedule_from_sites(s1):
        obs.append(twin.measure(**cmd))
    cols = deconvolve_sequence_dynamics(obs, correct_dynamics=True)
    s2_a = select_coarse_to_fine_stage2_sites(cols, n_select=8)
    s2_b = select_coarse_to_fine_stage2_sites(cols, n_select=8)
    assert s2_a == s2_b
    assert len(s2_a) == 8
    all_sites = s1 + s2_a
    assert len({(round(x, 6), round(y, 6)) for x, y in all_sites}) == 16
    assert_zero_test_overlap(all_sites)


def test_giessibl_cantilever_stability_sign_and_scaled_tikhonov_sensitivity() -> None:
    """Snap-in stability must trigger on steep attractive +dF/dz >= k, never on repulsive -dF/dz."""
    z = np.linspace(0.5, 10.0, 200)
    df_dummy = np.zeros_like(z)

    # 1. Steep attractive well: U(z) = -C/z => F(z) = -C/z^2 < 0, +dF/dz = +2C/z^3 > 0
    # At z = 0.5 A, C = 1.0 eV*A: +dF/dz = 2 / 0.125 = 16 eV/A^2 = 256.35 N/m
    f_attr = -1.0 / (z**2)
    diag_soft = inflection_point_diagnostic(z, df_dummy, z[::10], f_attr, k_n_per_m=10.0)
    diag_stiff = inflection_point_diagnostic(z, df_dummy, z[::10], f_attr, k_n_per_m=COPC_K_N_PER_M)
    assert diag_soft.max_pos_force_gradient_n_per_m > 100.0
    assert diag_soft.cantilever_stable is False
    assert diag_stiff.cantilever_stable is True

    # 2. Purely stiff repulsive wall: U(z) = +B*exp(-b*z) => F(z) > 0, +dF/dz < 0 (stiffens lever, no snap-in)
    # Even with huge negative dF/dz (>> k), mechanical stability V''(z) = k - dF/dz > k > 0 MUST hold!
    f_rep = 2.0 * np.exp(-2.0 * (z - 0.5))  # dF/dz = -4 eV/A^2 = -64 N/m at z=0.5 A
    diag_rep = inflection_point_diagnostic(z, df_dummy, z[::10], f_rep, k_n_per_m=5.0)
    assert diag_rep.max_pos_force_gradient_n_per_m <= 0.0
    assert diag_rep.cantilever_stable is True

    # 3. Scaled Tikhonov regularization must genuinely suppress noise-induced curvature as lam grows
    rng = np.random.default_rng(7)
    f_true = lambda s: -2.0 / (s + 3.0) ** 2
    z_s = np.linspace(0.2, 29.0, 120)
    df_clean = forward_df_from_force(z_s, f_true)
    df_noisy = df_clean + rng.normal(0.0, 0.25, size=len(z_s))
    z_out = np.linspace(0.2, 29.0, 145)
    r_clean = invert_tikhonov_matrix(z_s, df_clean, z_out_a=z_out, lam=1e-3)
    r_lo = invert_tikhonov_matrix(z_s, df_noisy, z_out_a=z_out, lam=1e-3)
    r_hi = invert_tikhonov_matrix(z_s, df_noisy, z_out_a=z_out, lam=1.0)
    noise_rough_lo = float(np.linalg.norm(np.diff(r_lo.force_ev_per_a - r_clean.force_ev_per_a, n=2)))
    noise_rough_hi = float(np.linalg.norm(np.diff(r_hi.force_ev_per_a - r_clean.force_ev_per_a, n=2)))
    assert noise_rough_hi < 0.70 * noise_rough_lo
    assert not np.allclose(r_lo.force_ev_per_a, r_hi.force_ev_per_a, atol=1e-4)


def test_sader_jarvis_mean_vs_closest_amplitude_shift() -> None:
    """Evaluating Sader-Jarvis on mean-position df(z_c) without the D = z_c - A shift degrades accuracy."""
    def u_true(z: np.ndarray) -> np.ndarray:
        m = np.exp(-0.72 * (z - 2.7))
        return 0.10 * (m**2 - 2.0 * m) - 0.24 / (z + 2.0)

    def f_true(z: np.ndarray) -> np.ndarray:
        m = np.exp(-0.72 * (z - 2.7))
        return 1.44 * 0.10 * m * (m - 1.0) - 0.24 / (z + 2.0) ** 2

    z_samp = np.linspace(0.1, 30.0, 300)
    df_center = forward_df_from_force(z_samp, f_true)
    z_eval = np.linspace(0.5, 29.0, 140)
    u_ref = u_true(z_eval) - u_true(np.array([z_eval[-1]]))[0]

    sj_aligned = invert_sader_jarvis(z_samp, df_center, z_out_a=z_eval, z_convention="mean")
    sj_unshifted = invert_sader_jarvis(z_samp, df_center, z_out_a=z_eval, z_convention="closest")

    err_aligned = float(np.sqrt(np.mean((sj_aligned.potential_ev - u_ref) ** 2)) / np.ptp(u_ref))
    err_unshifted = float(np.sqrt(np.mean((sj_unshifted.potential_ev - u_ref) ** 2)) / np.ptp(u_ref))
    assert err_aligned < 0.015
    assert err_unshifted > 5.0 * err_aligned

