# SPDX-License-Identifier: MIT
"""Tests for the ``adaptive_z_physics`` contender. Toy analytic data and the S1 fixture evaluator only
(split "fixture", seeds 900000+, clean). No production seed, data file, noise CSV or salt is touched, and
no twin is instantiated here."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.integrate import quad

from mic_agent import afm_3_5_adaptive_physics as ap
from mic_agent import afm_3_5_phase2_runner as rn
from mic_agent.afm_3_5_baseline import (
    ANCHOR_XYZ,
    EV_PER_A_TO_N,
    A_TO_M,
    PM_TO_A,
    BulkVdWModel,
    ProbeDynamicsParams,
    ProbeMeasurement,
    candidate_mesh_43,
)

FIX_SPLIT = "fixture"
FIX_SEED = 900003
P = ProbeDynamicsParams()


# ---------------------------------------------------------------- toy analytic world (no twin)
def _toy_force(x, y, z, *, mismatch=False):
    """Synthetic total force (eV/A): p=1 bulk plane + short-range term. ``mismatch`` swaps the short-range
    form for a Yukawa core + r^-6 tail that the arm's two-exponential trend cannot represent exactly."""
    c = 4.0 + 0.3 * (np.asarray(x) - 9.95) / 9.0 - 0.2 * (np.asarray(y) - 9.95) / 9.0
    fb = -c / (np.asarray(z) + 3.7) ** 2
    d = 0.1 * (1.0 + 0.3 * np.cos(np.asarray(x) / 3.0))
    zz = np.asarray(z)
    if mismatch:
        r = zz + 2.3
        fs = d * (2.6 * np.exp(-(r - 2.3) / 0.4) / r - 6.0 * 2.3 ** 6 / r ** 7)
    else:
        m = np.exp(-0.9 * (zz + 0.1))
        fs = 2.0 * 0.9 * d * m * (m - 1.0)
    return fb + fs


def _toy_df(x, y, z, **kw):
    return ap.df_from_force(np.asarray(z, dtype=float), lambda s: _toy_force(x, y, s, **kw), P)


def _toy_reset():
    return ProbeMeasurement(0, 0.0, 0.0, *ANCHOR_XYZ, float(_toy_df(9.95, 9.95, 29.0)), 0.0, 40.0, 0.0)


def _toy_measure(noise=0.0, seed=0):
    """Toy measure with the frozen nominal Z-settling + PI-PLL ODE (``simulate_probe_step``) driven by the
    analytic toy df field, starting from the toy reset state. No twin object is involved."""
    from mic_agent.afm_3_5_baseline import simulate_probe_step

    st = {"i": 0, "t": 0.0, "u": 1.0 + 0j, "b": float(_toy_df(9.95, 9.95, 29.0)), "z": ANCHOR_XYZ[2]}
    rng = np.random.default_rng(seed)

    def measure(batch):
        out = []
        for c in batch:
            st["i"] += 1
            st["t"] += c["dwell_s"]
            x, y = c["x_a"], c["y_a"]
            st["u"], st["b"], st["z"], dd, amp, ph = simulate_probe_step(
                st["u"], st["b"], st["z"], c["z_a"], c["dwell_s"], lambda zz: _toy_df(x, y, zz), P, n_sub=40)
            df = float(dd) + (rng.normal(0, noise) if noise else 0.0)
            out.append(ProbeMeasurement(st["i"], st["t"], c["dwell_s"], x, y, c["z_a"],
                                        0.02 * math.exp(-1.7 * st["z"]), df, float(amp), float(ph)))
        return out

    return measure


# ---------------------------------------------------------------- forward operator
def _quad_df(z, force_fn):
    """Independent finite-amplitude df: -f0/(pi k A) * int_{-1}^{1} F(z + A u) u / sqrt(1 - u^2) du."""
    a = P.amplitude_pm * PM_TO_A
    val, _ = quad(lambda u: force_fn(z + a * u) * u, -1.0, 1.0, weight="alg", wvar=(-0.5, -0.5), limit=200)
    return -P.f0_hz * val * EV_PER_A_TO_N / (math.pi * P.k_n_per_m * a * A_TO_M)


@pytest.mark.parametrize("z", [0.1, 0.5, 2.0, 7.3, 15.0, 29.0])
def test_forward_operator_matches_independent_quadrature(z):
    for delta in (1.5, 4.6, 12.0):
        got = float(ap.bulk_unit_df(np.array([z]), delta, P)[0])
        ref = _quad_df(z, lambda s: -1.0 / (s + delta) ** 2)
        assert got == pytest.approx(ref, rel=1e-9, abs=1e-12)
    for b in (0.4, 0.85, 2.5):
        got = float(ap.exp_unit_df(np.array([z]), b, P)[0])
        ref = _quad_df(z, lambda s: math.exp(-b * s))
        assert got == pytest.approx(ref, rel=1e-9, abs=1e-12)
    # Bulk basis is consistent with the frozen BulkVdWModel.df_hz (p = 1, unit C, no tilt).
    m = BulkVdWModel(p=1, c0=1.0, cx=0.0, cy=0.0, delta_a=4.6)
    assert float(ap.bulk_unit_df(np.array([z]), 4.6, P)[0]) == pytest.approx(float(m.df_hz(9.95, 9.95, z)), rel=1e-12)


# ---------------------------------------------------------------- joint fit on analytic data
def _analytic_trace(noise, seed, mismatch=False):
    cfg = ap.resolve_config(None)
    order, s1 = ap.scaffold_plan(cfg)
    rng = np.random.default_rng(seed)
    sites, sid, z = [], [], []
    for c in s1:
        key = (c["x_a"], c["y_a"])
        if key not in sites:
            sites.append(key)
        sid.append(sites.index(key))
        z.append(c["z_a"])
    z = np.array(z)
    sid = np.array(sid)
    df = np.array([float(_toy_df(c["x_a"], c["y_a"], c["z_a"], mismatch=mismatch)) for c in s1])
    df_n = df + (rng.normal(0, noise, len(df)) if noise else 0.0)
    zeros = np.zeros_like(z)
    return ap.DeconvolvedTrace(sites, sid, z, z.copy(), df_n, df_n.copy(), zeros, zeros, zeros, 1)


def _u_bulk_err(model, z=np.array([0.1, 1.0, 3.0, 8.0])):
    tru = BulkVdWModel(p=1, c0=4.0, cx=0.3, cy=-0.2, delta_a=3.7)
    return np.max(np.abs(model.potential_ev(9.95, 9.95, z, z_far_a=29.0) - tru.potential_ev(9.95, 9.95, z, z_far_a=29.0)))


def test_joint_fit_recovers_bulk_on_analytic_data_and_beats_far_only():
    tr = _analytic_trace(0.0, 0)
    pf = ap.pooled_fit(tr, ap.resolve_config(None))
    assert pf.info["bulk_source"] == "joint"
    assert pf.bulk.delta_a == pytest.approx(3.7, abs=0.02)
    assert pf.bulk.c0 == pytest.approx(4.0, rel=5e-3)
    assert pf.bulk.cx == pytest.approx(0.3, abs=0.02) and pf.bulk.cy == pytest.approx(-0.2, abs=0.02)
    far = ap.pooled_fit(tr, ap.resolve_config({"joint_z_min_a": 100.0}))
    assert far.info["bulk_source"].startswith("far_only")
    assert _u_bulk_err(pf.bulk) < 0.2 * _u_bulk_err(far.bulk)  # the far-only scaffold is biased by the tail
    # Noisy analytic data: joint error stays bounded (5 draws, sigma 0.04 Hz).
    errs = [_u_bulk_err(ap.pooled_fit(_analytic_trace(0.04, s), ap.resolve_config(None)).bulk) for s in range(5)]
    assert np.median(errs) < 0.05


def test_joint_fit_under_short_range_mismatch_is_monitored_and_bounded():
    tr = _analytic_trace(0.0, 0, mismatch=True)
    pf = ap.pooled_fit(tr, ap.resolve_config(None))
    assert pf.info["bulk_source"] in ("joint", "far_only_guard")
    assert "chi2_far" in pf.info["far_only"] and "joint" in pf.info
    assert _u_bulk_err(pf.bulk) < 0.08  # eV at contact, ~8 % of the bulk well


def test_columns_with_too_few_far_points_never_enter_the_bulk_fit():
    tr = _analytic_trace(0.0, 0)
    # Append a short near-contact column (no far points) with a wildly wrong df that would bias any fit using it.
    extra_z = np.array([6.0, 3.0, 1.0, 0.1])
    n0 = len(tr.sites)
    tr.sites.append((5.0, 5.0))
    tr.site_id = np.concatenate([tr.site_id, np.full(4, n0)])
    for name in ("z_cmd", "z_act"):
        setattr(tr, name, np.concatenate([getattr(tr, name), extra_z]))
    for name in ("df_obs", "df_eq"):
        setattr(tr, name, np.concatenate([getattr(tr, name), np.full(4, -500.0)]))
    for name in ("current", "phase_obs", "phase_pred"):
        setattr(tr, name, np.concatenate([getattr(tr, name), np.zeros(4)]))
    pf = ap.pooled_fit(tr, ap.resolve_config(None))
    assert n0 in pf.info["excluded_sites"] and n0 not in pf.info["eligible_sites"]
    assert pf.bulk.delta_a == pytest.approx(3.7, abs=0.02)
    tr2 = _analytic_trace(0.0, 0)
    tr2.z_act = np.minimum(tr2.z_act, 7.0)
    tr2.z_cmd = tr2.z_act.copy()
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.pooled_fit(tr2, ap.resolve_config(None))


# ---------------------------------------------------------------- schedule, EIG, feasibility
def test_execute_256_exact_mesh_commands_and_pre_measure_eig():
    from mic_agent.afm_3_5_phase2_eval import assert_real_xy_allowed

    sent = []
    base = _toy_measure()

    def measure(batch):
        sent.append([dict(c) for c in batch])
        return base(batch)

    reset = _toy_reset()
    obs, eig, recon = ap.execute(ap.ARM_NAME, reset, measure)
    cmds = [c for b in sent for c in b]
    assert len(sent) == 2 and len(cmds) == 256 and len(obs) == 257 and obs[0] is reset
    mesh = candidate_mesh_43()
    for c in cmds:
        assert set(c) == {"x_a", "y_a", "z_a", "dwell_s"} and c["dwell_s"] == 0.05
        assert np.any(mesh == c["x_a"]) and np.any(mesh == c["y_a"])  # bitwise mesh nodes, no snapping
        assert_real_xy_allowed(c["x_a"], c["y_a"])
        assert 0.1 <= c["z_a"] <= 29.0
    xy = {(c["x_a"], c["y_a"]) for c in cmds}
    assert 20 <= len(xy) <= 26
    assert sum(c["z_a"] >= 8.0 for c in cmds) >= 90
    # EIG equals a fresh nominal observer committed on the same commands (pre-measure, locations only).
    ref = rn.NominalEIGObserver(sigma_df_fn=None).commit(cmds)
    assert np.allclose(eig, ref, rtol=0, atol=0)
    assert all(math.isfinite(e) and e >= 0 for e in eig)
    rn.validate_policy_output(obs, eig, recon, reset, obs[1:])
    # Max coverage hole on the 31x31 evaluation grid is below the uniform 4x4 lattice's 4.219 A.
    ax = np.linspace(1.0, 18.9, 31)
    g = np.array([(a, b) for a in ax for b in ax])
    s = np.array(sorted(xy))
    hole = np.max(np.min(np.hypot(g[:, None, 0] - s[None, :, 0], g[:, None, 1] - s[None, :, 1]), axis=1))
    assert hole < 4.219


def _visits(paid):
    """Contiguous same-XY blocks in time order."""
    blocks = []
    for o in paid:
        key = (o.command_x_a, o.command_y_a)
        if not blocks or blocks[-1][0] != key:
            blocks.append((key, []))
        blocks[-1][1].append(o.command_z_a)
    return blocks


def test_every_sweep_strictly_descends_by_default_and_jumps_stay_inside_support():
    obs, _, recon = ap.execute(ap.ARM_NAME, _toy_reset(), _toy_measure())
    paid = obs[1:]
    assert (paid[0].command_x_a, paid[0].command_y_a, paid[0].command_z_a) == ANCHOR_XYZ
    blocks = _visits(paid)
    assert len(blocks) == 24 and len({k for k, _ in blocks}) == 24  # each site visited once, contiguous
    for _, zs in blocks:  # every scaffold sweep and every adaptive near mini-sweep
        assert len(zs) >= 2 and all(b < a for a, b in zip(zs[:-1], zs[1:]))
    for (_, prev), (_, nxt) in zip(blocks[:-1], blocks[1:]):
        # After an XY jump the stage travels from prev[-1] to nxt[0]; both lie inside the new column's range.
        assert min(nxt) <= prev[-1] <= max(nxt)
    assert recon.fit_info["schedule"]["stage2_steps"] == 256 - recon.fit_info["schedule"]["stage1_steps"]


def test_zigzag_is_explicit_ablation_only():
    assert ap.DEFAULT_CONFIG["sweep_mode"] == "descending"
    obs, _, _ = ap.execute(ap.ARM_NAME, _toy_reset(), _toy_measure(), config={"sweep_mode": "zigzag"})
    blocks = _visits(obs[1:])
    assert any(all(b > a for a, b in zip(zs[:-1], zs[1:])) for _, zs in blocks)  # some ascend
    for (_, prev), (_, nxt) in zip(blocks[:-1], blocks[1:]):
        assert prev[-1] == nxt[0]


def test_full_mesh_passes_guard_and_any_refusal_raises_without_filtering(monkeypatch):
    from mic_agent import afm_3_5_phase2_eval as p2

    assert ap.assert_full_mesh_allowed() == 1849
    assert not hasattr(ap, "allowed_mesh_mask")
    real = p2.assert_real_xy_allowed
    bad = ap.node_xy(0, 42)  # a scaffold node

    def refuse(x, y):
        if (float(x), float(y)) == bad:
            raise p2.GuardViolation("test refusal")
        return real(x, y)

    monkeypatch.setattr(p2, "assert_real_xy_allowed", refuse)
    sent = []
    meas = _toy_measure()
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.execute(ap.ARM_NAME, _toy_reset(), lambda b: (sent.append(b), meas(b))[1])
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.assert_full_mesh_allowed()
    assert sent == []  # refused before the first batch is issued


@pytest.mark.parametrize("bad", [{"min_far_points": 1}, {"min_far_points": 1.5}, {"min_far_points": True},
                                 {"far_z_min_a": 7.9}, {"joint_z_min_a": 0.05}, {"sweep_mode": "ascending"},
                                 {"scaffold_far_levels_a": [29.0, 7.0]}, {"residual_taper_a": 0.0}])
def test_config_refuses_weakened_rules(bad):
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.resolve_config(bad)


def test_joint_full_curve_from_contact_is_available_as_ablation():
    cfg = ap.resolve_config({"joint_z_min_a": 0.1})
    pf = ap.pooled_fit(_analytic_trace(0.0, 0), cfg)
    assert pf.info["bulk_source"] == "joint" and pf.info["joint"]["n_points"] == 165
    assert pf.bulk.delta_a == pytest.approx(3.7, abs=0.02)


# ---------------------------------------------------------------- bounded continuation outside support
def _bound_violation(z_grid, dense, zu, ru):
    out = (z_grid < zu[0]) | (z_grid > zu[-1])
    bound = max(abs(ru[0]), abs(ru[-1]))
    return float(np.max(np.abs(dense[out])) - bound) if np.any(out) else -1.0


@pytest.mark.parametrize("zlo,zhi", [(1.5, 5.0), (0.1, 3.0), (2.0, 8.5), (0.6, 0.6)])
def test_truncated_column_residual_is_bounded_outside_support(zlo, zhi):
    from mic_agent.afm_3_5_baseline import invert_tikhonov_matrix

    z_grid = np.linspace(0.1, 29.0, 290)
    rng = np.random.default_rng(7)
    zu = np.unique(np.linspace(zlo, zhi, 6)) if zhi > zlo else np.array([zlo])
    ru = -2.0 * np.exp(-zu) + rng.normal(0.0, 0.3, zu.size) * (1.0 + (np.arange(zu.size) % 2))
    kz, kr = ap.residual_continuation_knots(zu, ru, 1.5, 0.1, 29.0)
    assert kz[0] == 0.1 and kz[-1] == 29.0 and np.all(np.diff(kz) > 0)
    inv = ap.invert_residual_tikhonov(kz, kr, z_grid)
    tol = 0.05 * max(abs(ru[0]), abs(ru[-1])) + 1e-9
    assert _bound_violation(z_grid, inv.df_dense_hz, zu, ru) <= tol
    assert np.all(inv.df_dense_hz[z_grid >= zhi + 1.5 + 0.05] == 0.0)
    assert np.all(np.isfinite(inv.potential_ev)) and inv.potential_ev[-1] == 0.0
    if zu.size >= 3 and zhi <= 6.0:
        # Regression guard: the unbounded frozen path on the same samples extrapolates past the edge values.
        raw = invert_tikhonov_matrix(zu, ru, z_out_a=z_grid, lam=1e-2, far_fn=lambda s: np.zeros_like(s),
                                     far_force_tail_a=0.0, z_blend_lo=4.5, z_blend_hi=9.0)
        assert _bound_violation(z_grid, raw.df_dense_hz, zu, ru) > tol


def test_knots_refuse_bad_support_and_inversion_refuses_non_spanning_knots():
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.residual_continuation_knots(np.array([2.0, 1.0]), np.array([0.0, 0.0]), 1.5)
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.invert_residual_tikhonov(np.array([1.0, 5.0]), np.array([0.1, 0.0]), np.linspace(0.1, 29.0, 290))


def test_reconstruct_truncated_columns_bounded_and_gauged():
    meas = _toy_measure(noise=0.05, seed=11)
    mesh = candidate_mesh_43()
    far = [29.0, 24.0, 19.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0, 0.1]
    cmds = []
    for (ix, iy), zs in (((4, 4), far), ((38, 6), far), ((20, 36), far), ((12, 25), [4.0, 3.0, 2.2, 1.6]),
                         ((30, 30), [2.5, 1.0, 0.4])):
        cmds += [{"x_a": float(mesh[ix]), "y_a": float(mesh[iy]), "z_a": z, "dwell_s": 0.05} for z in zs]
    obs = [_toy_reset()] + meas(cmds)
    rec = ap.reconstruct(obs)
    assert rec.fit_info["excluded_sites"] == [3, 4]
    assert rec.fit_info["residual_support_a"][3] == pytest.approx([1.6, 4.0], abs=0.2)
    for s in (3, 4):
        col = rec.columns[s]
        lo, hi = rec.fit_info["residual_support_a"][s]
        far_part = rec.col_df_sr_hz[s][rec.z_grid_a > hi + 1.5 + 0.05]
        trend_far = rec.col_df_sr_hz[s][-1]
        assert np.all(np.isfinite(rec.col_df_sr_hz[s]))
        assert np.max(np.abs(far_part)) <= np.max(np.abs(rec.col_df_sr_hz[s][rec.z_grid_a <= hi])) + 1e-9
        assert abs(trend_far) < 1e-6 and rec.col_u_apex_ev[s][-1] == 0.0


def test_contract_refusals():
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.execute("uniform_4x4_tik", _toy_reset(), _toy_measure())
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.execute(ap.ARM_NAME, _toy_reset(), _toy_measure(), strategy_seed=10010)
    with pytest.raises(ap.AdaptivePhysicsError):
        ap.resolve_config({"case_seed": 3})
    assert rn.resolve_execute(ap.ARM_NAME) is ap.execute


# ---------------------------------------------------------------- reconstruction geometry and gauge
@pytest.fixture(scope="module")
def toy_run():
    return ap.execute(ap.ARM_NAME, _toy_reset(), _toy_measure(noise=0.02, seed=3))


def test_gauge_exactly_zero_at_29_for_any_subset(toy_run):
    _, _, recon = toy_run
    q = np.array([[3.0, 4.0], [12.2, 17.1], [9.95, 9.95]])
    full_z = np.linspace(0.1, 29.0, 101)
    full = recon.predict_potentials(q, full_z)
    for z_sub in (np.array([29.0]), np.array([0.5, 3.0, 29.0]), np.array([1.0, 2.0])):
        sub = recon.predict_potentials(q, z_sub)
        for k in ("u_total_ev", "u_apex_ev", "u_bulk_ev"):
            assert sub[k].shape == (3, len(z_sub)) and np.all(np.isfinite(sub[k]))
        if z_sub[-1] == 29.0:
            for k in ("u_total_ev", "u_apex_ev", "u_bulk_ev"):
                assert np.all(sub[k][:, -1] == 0.0)
        # Subsets are the same field as the full grid (bulk analytic, apex interpolated on one internal grid).
        exp_b = recon.bulk_model.potential_ev(q[:, 0:1], q[:, 1:2], z_sub[None, :], z_far_a=29.0)
        assert np.allclose(sub["u_bulk_ev"], exp_b, rtol=0, atol=1e-15)
    assert np.allclose(full["u_total_ev"], full["u_apex_ev"] + full["u_bulk_ev"], atol=1e-15)
    obsv = recon.predict_observables(q, full_z)
    assert obsv["df_hz"].shape == (3, 101) and np.all(obsv["current_na"] >= 0)


def test_recovers_toy_field_and_observables(toy_run):
    _, _, recon = toy_run
    q = np.array([[5.0, 6.0], [14.0, 12.0]])
    z = np.linspace(0.5, 29.0, 60)
    pred_df = recon.predict_observables(q, z)["df_hz"]
    tru_df = np.stack([_toy_df(x, y, z) for x, y in q])
    assert np.sqrt(np.mean((pred_df - tru_df) ** 2)) < 0.05 * np.ptp(tru_df)


def test_revisits_noncontiguous_columns_and_whole_column_prefix():
    meas = _toy_measure()
    mesh = candidate_mesh_43()
    far = [29.0, 20.0, 14.0, 10.0, 8.0]
    near = [6.0, 3.0, 1.5, 0.5, 0.1]
    a, b, c = (mesh[5], mesh[5]), (mesh[30], mesh[12]), (mesh[18], mesh[36])
    cmds = []
    for (x, y), zs in ((a, far), (b, far + near), (a, near), (c, far + near[::-1][:2]), (b, [2.0, 0.3])):
        cmds += [{"x_a": float(x), "y_a": float(y), "z_a": z, "dwell_s": 0.05} for z in zs]
    obs = [_toy_reset()] + meas(cmds)
    rec = ap.reconstruct(obs)
    assert len(rec.columns) == 3  # unique XY sites, revisits merged
    idx = rec.site_obs_indices
    assert sorted(i for s in idx for i in s) == list(range(1, len(obs)))
    assert idx[0] == list(range(1, 6)) + list(range(16, 21))  # non-contiguous visits of site a
    assert sorted(rec.fit_info["eligible_sites"]) == [0, 1, 2]
    pots = rec.predict_potentials(np.array([[9.0, 9.0]]), np.linspace(0.1, 29.0, 101))
    assert all(np.all(np.isfinite(v)) for v in pots.values())
    # Prefix of whole columns: first two contiguous column blocks only.
    pre = ap.reconstruct(obs[: 1 + 5 + 10])
    assert len(pre.columns) == 2 and pre.fit_info["eligible_sites"] == [0, 1]
    assert np.all(np.isfinite(pre.predict_potentials(np.array([[9.0, 9.0]]))["u_total_ev"]))
    assert np.isfinite(pre.columns[0].phase_residual_rms_rad)


# ---------------------------------------------------------------- S1 fixture evaluator end to end
def _fixture_client():
    from mic_agent.afm_3_5_phase2_eval import EvaluatorClient
    return EvaluatorClient("fixture")


def test_fixture_episode_end_to_end_scored_evaluator_side():
    from mic_agent.afm_3_5_phase2_score import score_fixture

    res = rn.run_episode(ap.ARM_NAME, FIX_SEED, "clean", split=FIX_SPLIT, client_factory=_fixture_client,
                         score_fn=score_fixture)
    rec, tr = res["record"], res["trace"]
    assert rec["failed"] is False, rec["error"]
    m = rec["metrics"]
    assert m["status"] == "ok" and m["n_sampled_sites"] == 24
    for k in ("total_nrmse", "apex_nrmse", "bulk_nrmse"):
        assert math.isfinite(m[k]) and m[k] < 0.05  # clean fixture sanity bound, not a benchmark claim
    assert len(tr["obs"]) == 257 and len(tr["predicted_eig_per_s"]) == 256
    assert rec["timing"]["policy_wall_s"] < 5.0
