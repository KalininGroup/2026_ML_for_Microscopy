# SPDX-License-Identifier: MIT
"""physics_gp_adaptive_z tests. Mock observations from analytic toy force laws (no twin, no data file, no
production seed) plus one S1 fixture-evaluator episode (split "fixture", clean, toy scorer)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from mic_agent import afm_3_5_adaptive_gp as ag
from mic_agent import afm_3_5_adaptive_gp_model as gm
from mic_agent.afm_3_5_baseline import (
    ANCHOR_XYZ,
    BulkVdWModel,
    ProbeDynamicsParams,
    ProbeMeasurement,
    candidate_mesh_43,
    forward_df_from_force,
    simulate_probe_step,
)

FIX_SEED = 900001


def _toy_force(x, y, z):
    """Toy truth (eV/A): p=1 bulk plane + Morse-like short range with lateral modulation. Not twin constants."""
    c = 3.0 + 0.3 * (x - 9.95) / 8.95
    d = 0.12 * (1.0 + 0.3 * math.sin(0.5 * x) * math.cos(0.4 * y))
    a, ze = 1.2, 0.4
    e = np.exp(-a * (z - ze))
    return -c / (z + 5.0) ** 2 + 2.0 * a * d * (e * e - e)


def _toy_measure(noise_sd=0.0, seed=0):
    """Mock instrument: clean toy df through the public nominal PI-PLL + Z-settling step (simulate_probe_step)."""
    st = {"i": 0, "t": 0.0, "u": 1.0 + 0j, "b": 0.0, "z": ANCHOR_XYZ[2]}
    rng = np.random.default_rng(seed)

    def measure(batch):
        out = []
        for c in batch:
            st["i"] += 1
            st["t"] += c["dwell_s"]
            x, y, z = c["x_a"], c["y_a"], c["z_a"]

            def fn(s, x=x, y=y):
                return forward_df_from_force(np.atleast_1d(np.asarray(s, float)), lambda q: _toy_force(x, y, q))

            st["u"], st["b"], st["z"], df, amp, ph = simulate_probe_step(st["u"], st["b"], st["z"], z, c["dwell_s"],
                                                                         fn, ProbeDynamicsParams())
            out.append(ProbeMeasurement(st["i"], st["t"], c["dwell_s"], x, y, z, 1e-3 * math.exp(-st["z"]),
                                        df + noise_sd * rng.standard_normal(), amp, ph))
        return out

    return measure


def _reset():
    return ProbeMeasurement(0, 0.0, 0.0, *ANCHOR_XYZ, 0.0, 0.0, 40.0, 0.0)


_CACHE: dict = {}


def _episode():
    if "ep" not in _CACHE:
        sent = []
        base = _toy_measure(noise_sd=0.01, seed=3)

        def measure(batch):
            sent.append([dict(c) for c in batch])
            return base(batch)

        obs, eig, recon = ag.execute(ag.ARM, _reset(), measure,
                                     config={"sigma_df_fn": lambda z: np.full_like(np.asarray(z, float), 0.01)})
        _CACHE["ep"] = (obs, eig, recon, sent)
    return _CACHE["ep"]


def _cfg():
    return {"sigma_df_fn": lambda z: np.full_like(np.asarray(z, float), 0.01)}


# ---------------------------------------------------------------- forward operator
def test_operator_matches_independent_quadrature_and_bulk_model():
    f = gm.Features(4.0, 0.6, ag.DEFAULT_CONFIG["ratios"])
    z = np.array([0.1, 0.5, 1.3, 3.0, 7.5, 15.0, 29.0])
    O = f.op(z)
    for c in range(f.D):
        ref = forward_df_from_force(z, lambda s, c=c: -f.d1(s)[..., c])
        np.testing.assert_allclose(O[:, c], ref, rtol=1e-12, atol=1e-12)
    bulk = BulkVdWModel(p=1, c0=2.5, cx=0.0, cy=0.0, delta_a=4.0)
    np.testing.assert_allclose(2.5 * O[:, 0], bulk.df_hz(5.0, 5.0, z), rtol=1e-12)
    np.testing.assert_allclose(2.5 * f.pot(z)[:, 0], bulk.potential_ev(5.0, 5.0, z, z_far_a=29.0), atol=1e-14)


def test_features_integrate_from_force_and_vanish_exactly_at_29():
    f = gm.Features(3.0, 0.45, ag.DEFAULT_CONFIG["ratios"])
    zz = np.linspace(0.1, 29.0, 20001)
    pot = f.pot(zz)
    force = -f.d1(zz)
    # U(z) = int_z^29 F(s) ds, independent trapezoid integration of the analytic force
    integ = -cumulative_trapezoid(force[::-1], zz[::-1], axis=0, initial=0.0)[::-1]
    np.testing.assert_allclose(pot, integ, atol=2e-4 * np.abs(pot).max())
    np.testing.assert_allclose(f.d2(zz)[1:-1], np.gradient(f.d1(zz), zz, axis=0)[1:-1], rtol=1e-3, atol=1e-6)
    assert np.all(f.pot(np.array([29.0])) == 0.0)


# ---------------------------------------------------------------- schedule and contract
def test_execute_spends_exact_budget_on_exact_mesh_nodes():
    obs, eig, recon, sent = _episode()
    cmds = [c for b in sent for c in b]
    assert len(obs) == 257 and obs[0] == _reset() and len(cmds) == 256
    assert all(set(c) == {"x_a", "y_a", "z_a", "dwell_s"} for c in cmds)
    assert all(c["dwell_s"] == 0.05 for c in cmds) and abs(math.fsum(c["dwell_s"] for c in cmds) - 12.8) < 1e-9
    mesh = set(candidate_mesh_43().tolist())
    assert all(c["x_a"] in mesh and c["y_a"] in mesh for c in cmds)  # bitwise mesh nodes, no snapping
    assert all(0.1 <= c["z_a"] <= 29.0 for c in cmds)
    # resets are a separate evaluator RPC that the policy never issues; every command here is a paid measure step
    for b in sent[1:]:  # adaptive mini-sweeps: one site, strictly descending
        assert len({(c["x_a"], c["y_a"]) for c in b}) == 1
        assert all(b[i]["z_a"] > b[i + 1]["z_a"] for i in range(len(b) - 1))
    e = np.asarray(eig)
    assert e.shape == (256,) and np.all(np.isfinite(e)) and np.all(e >= 0.0)
    assert recon.diagnostics_gp["n_bulk_sites"] >= 2


def test_execute_recon_is_identical_to_reconstruct_and_gauge_is_exact():
    obs, _eig, recon, _ = _episode()
    again = ag.reconstruct(obs, config=_cfg())
    q = np.array([[1.0, 1.0], [7.3, 12.1], [18.9, 4.0]])
    z = np.linspace(0.1, 29.0, 101)
    a, b = recon.predict_potentials(q, z), again.predict_potentials(q, z)
    for k in ("u_total_ev", "u_apex_ev", "u_bulk_ev", "sigma_total_ev", "sigma_apex_ev"):
        assert a[k].shape == (3, 101)
        np.testing.assert_array_equal(a[k], b[k])
        assert np.all(a[k][:, -1] == 0.0)  # exact far-zero gauge, SDs exactly zero at 29 A
    np.testing.assert_allclose(a["u_total_ev"], a["u_apex_ev"] + a["u_bulk_ev"], atol=1e-14)
    assert np.all(a["sigma_total_ev"][:, :-1] > 0) and np.all(a["sigma_apex_ev"][:, :-1] > 0)
    sub = recon.predict_potentials(q, np.array([5.0, 29.0]))  # gauge fixed at 29 A for any z subset
    np.testing.assert_allclose(sub["u_total_ev"][:, 0], recon.predict_potentials(q, np.array([5.0]))["u_total_ev"][:, 0])
    assert np.all(sub["u_total_ev"][:, 1] == 0.0) and np.all(sub["sigma_total_ev"][:, 1] == 0.0)
    o = recon.predict_observables(q, z)
    assert o["df_hz"].shape == (3, 101) and np.all(o["current_na"] >= 0.0) and np.all(np.isfinite(o["df_hz"]))
    for bad_q, bad_z in ((np.array([[-1.0, 2.0]]), z), (q, np.array([31.0])), (q, np.array([np.nan])),
                         (np.ones(3), z)):
        with pytest.raises(ValueError):
            recon.predict_potentials(bad_q, bad_z)


def test_reconstruction_recovers_toy_truth():
    obs, _eig, recon, _ = _episode()
    q = np.array([[4.0, 4.0], [12.0, 9.0], [16.0, 15.0]])
    z = np.linspace(0.3, 29.0, 60)
    u = recon.predict_potentials(q, z)["u_total_ev"]
    zz = np.linspace(0.3, 29.0, 6000)
    for i, (x, y) in enumerate(q):
        f = _toy_force(x, y, zz)
        ut = -cumulative_trapezoid(f[::-1], zz[::-1], initial=0.0)[::-1]
        err = u[i] - np.interp(z, zz, ut)
        assert float(np.sqrt(np.mean(err ** 2))) < 0.05 * float(np.ptp(ut))


def test_contract_guards():
    with pytest.raises(ag.GPPolicyError):
        ag.execute("uniform_4x4_tik", _reset(), _toy_measure())
    with pytest.raises(ag.GPPolicyError):
        ag.execute(ag.ARM, _reset(), _toy_measure(), strategy_seed=10010)
    with pytest.raises(ag.GPPolicyError):
        ag.execute(ag.ARM, _reset(), _toy_measure(), config={"case_seed": 1})
    with pytest.raises(ag.GPPolicyError):
        ag.execute(ag.ARM, _reset(), _toy_measure(), config={"gp": {"twin_period": 1.0}})
    import json
    json.dumps(ag.DEFAULT_CONFIG)
    mesh = candidate_mesh_43()
    cands = ag.candidate_sites(ag.DEFAULT_CONFIG["cand_stride"])
    assert all(x in mesh and y in mesh for x, y in cands) and (float(mesh[42]), float(mesh[42])) in cands


# ---------------------------------------------------------------- geometry, revisits, eligibility
def _obs_from_cmds(cmds, noise_sd=0.0):
    return [_reset()] + _toy_measure(noise_sd)(cmds)


def _col(ix, iy, zs):
    m = candidate_mesh_43()
    return [{"x_a": float(m[ix]), "y_a": float(m[iy]), "z_a": float(z), "dwell_s": 0.05} for z in zs]


def test_revisits_noncontiguous_singletons_and_incremental_equals_batch():
    far = [29.0, 20.0, 12.0, 8.5, 5.0, 2.0, 0.8, 0.2]
    cmds = _col(5, 5, far) + _col(30, 10, [3.0, 1.0, 0.3]) + _col(5, 5, [2.5, 1.2, 0.4]) \
        + _col(20, 35, [1.5]) + _col(36, 36, far)
    obs = _obs_from_cmds(cmds)
    gcfg, sig, _ = ag._cfg(_cfg())
    s1 = ag._Session(obs[0], gcfg, sig)
    s1.add_all(obs[1:])
    s2 = ag._Session(obs[0], gcfg, sig)
    for a, b in ((0, 5), (5, 9), (9, 14), (14, 15), (15, 20), (20, 23)):  # chunks cut inside columns too
        s2.add(obs[1 + a:1 + b])
    assert len(s1.cols) == 5 and len(s2.cols) == 5
    for a, b in zip(s1.cols, s2.cols):
        np.testing.assert_array_equal(a.df_eq_hz, b.df_eq_hz)
        np.testing.assert_array_equal(a.z_act_a, b.z_act_a)
    d = s1.arrays()
    assert len(d["sites"]) == 4  # unique XY: the revisited site is one site
    assert d["site_bulk_ok"].tolist() == [True, False, False, True]
    assert len(d["z"]) == 23
    rec = ag.reconstruct(obs, config=_cfg())
    assert [len(c.z_act_a) for c in rec.columns] == [8, 3, 3, 1, 8]
    p = rec.predict_potentials(np.array([[9.0, 9.0]]), np.array([0.5, 29.0]))
    assert np.all(np.isfinite(p["u_total_ev"])) and p["u_total_ev"][0, 1] == 0.0


def test_columns_without_two_far_points_never_inform_bulk_coefficients():
    far = [29.0, 20.0, 12.0, 8.5, 5.0, 2.0, 0.8, 0.2]
    base = _col(5, 5, far) + _col(36, 36, far) + _col(30, 8, [9.0, 4.0, 1.0, 0.2])  # one settled z >= 8 point
    obs = _obs_from_cmds(base)
    tampered = list(obs)
    for i in range(17, 21):
        tampered[i] = dataclasses.replace(obs[i], frequency_shift_hz=obs[i].frequency_shift_hz - 0.5)
    gcfg, sig, _ = ag._cfg(_cfg())
    betas = []
    for o in (obs, tampered):
        s = ag._Session(o[0], gcfg, sig)
        s.add_all(o[1:])
        assert s.arrays()["site_bulk_ok"].tolist() == [True, True, False]
        s.condition()  # fixed hyper-parameters: only the data differ
        betas.append(s.gp.beta.copy())
    np.testing.assert_array_equal(betas[0], betas[1])


# ---------------------------------------------------------------- EIG
def test_block_eig_matches_brute_force_conditioning():
    far = [29.0, 20.0, 12.0, 8.5, 5.0, 2.0, 0.8, 0.2]
    obs = _obs_from_cmds(_col(5, 5, far) + _col(36, 20, far))
    gcfg, sig, _ = ag._cfg({**_cfg(), "gp": {"beta_z_min_a": 0.0}})  # all obs update beta: cut == joint
    s = ag._Session(obs[0], gcfg, sig)
    s.add_all(obs[1:])
    s.condition()
    cmds = _col(20, 30, [3.0, 1.5, 0.6, 0.2])
    eig = s.block_eig(cmds)
    zp = s.settle_chain([c["z_a"] for c in cmds])
    # brute force: rebuild the exact GP with the earlier block steps appended as (value-free) observations
    d = s.arrays()
    site = np.array([[cmds[0]["x_a"], cmds[0]["y_a"]]])
    sites = np.vstack([d["sites"], site])
    for i, c in enumerate(cmds):
        O = np.vstack([s.feat.op(d["z"]), s.feat.op(zp[:i])])
        mean0, _ = s.gp.posterior(site)
        nv_pre = s.noise_var(zp, s.feat.op(zp) @ mean0[0], None)
        nv = np.concatenate([s.noise_var(d["z"], d["df_eq"], d["df_eq"] - d["df_obs"]), nv_pre[:i]])
        y = np.concatenate([d["df_eq"], np.zeros(i)])
        idx = np.concatenate([d["sidx"], np.full(i, len(d["sites"]))])
        gp = gm.OperatorGP(sites, idx, O, y, nv, np.ones(len(y), bool), tau=s._taus(s.hyp["tau"], s.feat.D),
                           lxy=s.hyp["lxy"], kappa0=gcfg["kappa0"], b_diag=s._b_diag(), c_hat=s.c_hat)
        _, cov = gp.posterior(site)
        o = s.feat.op(zp[i:i + 1])[0]
        var = float(o @ cov[0] @ o)
        want = 0.5 * math.log1p(var / nv_pre[i]) / 0.05
        assert eig[i] == pytest.approx(want, rel=1e-6, abs=1e-9)
    assert all(e >= 0 and math.isfinite(e) for e in eig)


def test_predicted_eig_for_trace_uses_only_past_columns():
    from mic_agent.afm_3_5_baseline import descending_cubic_z_levels
    zl = descending_cubic_z_levels()
    cmds = _col(0, 0, zl) + _col(14, 0, zl) + _col(28, 14, zl) + _col(42, 42, zl)
    obs = _obs_from_cmds(cmds, noise_sd=0.01)
    e1 = ag.predicted_eig_for_trace(obs, config=_cfg())
    assert len(e1) == 64 and all(math.isfinite(v) and v >= 0 for v in e1)
    changed = list(obs)
    for i in range(33, 65):  # future columns 3 and 4 change
        changed[i] = dataclasses.replace(obs[i], frequency_shift_hz=obs[i].frequency_shift_hz + 0.3)
    e2 = ag.predicted_eig_for_trace([dataclasses.asdict(o) for o in changed], config=_cfg())
    assert e2[:48] == e1[:48]  # column 3's EIG depends only on columns 1-2


def test_giessibl_regulariser_adds_virtual_constraints_without_clipping():
    far = [29.0, 20.0, 12.0, 8.5, 5.0, 2.0, 0.8, 0.2]
    obs = _obs_from_cmds(_col(5, 5, far) + _col(36, 20, far) + _col(20, 36, far))
    rec = ag.reconstruct(obs, config={**_cfg(), "gp": {"giessibl_eta": 1e-6, "giessibl_rounds": 1}})
    assert rec.diagnostics_gp["n_virtual"] >= 1
    p = rec.predict_potentials(np.array([[9.0, 9.0]]), np.linspace(0.1, 29.0, 50))
    assert np.all(np.isfinite(p["u_total_ev"])) and np.all(np.isfinite(p["sigma_total_ev"]))
    plain = ag.reconstruct(obs, config=_cfg())
    assert plain.diagnostics_gp["n_virtual"] == 0


# ---------------------------------------------------------------- S1 fixture evaluator (clean, toy scorer)
def test_run_episode_on_s1_fixture_evaluator():
    from mic_agent import afm_3_5_phase2_runner as rn
    from mic_agent.afm_3_5_phase2_eval import EvaluatorClient

    def toy_score(case_seed, condition, obs, recon):
        qxy = np.array([[5.0, 5.0], [12.0, 9.0]])
        u = recon.predict_potentials(qxy, np.linspace(0.1, 29.0, 101))
        return {"total_nrmse": float(np.abs(u["u_total_ev"]).mean()), "apex_nrmse": 0.0, "bulk_nrmse": 0.0,
                "sigma_zero_at_29": bool(np.all(u["sigma_total_ev"][:, -1] == 0.0))}

    res = rn.run_episode(ag.ARM, FIX_SEED, "clean", split="fixture", client_factory=lambda: EvaluatorClient("fixture"),
                         score_fn=toy_score)
    rec, tr = res["record"], res["trace"]
    assert rec["failed"] is False, rec["error"]
    assert rec["metrics"]["sigma_zero_at_29"] is True
    assert len(tr["obs"]) == 257 and len(tr["predicted_eig_per_s"]) == 256
    assert rec["timing"]["policy_wall_s"] < 30.0


# ---------------------------------------------------------------- config contract (flat integration shape)
def _sig01(z):
    return np.full_like(np.asarray(z, float), 0.01)


def test_flat_default_config_is_accepted_and_equals_nested_shape():
    flat = {**ag.DEFAULT_CONFIG, "sigma_df_fn": _sig01}
    g1, s1, p1 = ag._cfg(flat)
    g2, s2, p2 = ag._cfg({"gp": {}, "sigma_df_fn": _sig01})
    g3, _, _ = ag._cfg({"sigma_df_fn": _sig01})
    assert g1 == g2 == g3 == ag.DEFAULT_CONFIG and s1 is s2 is _sig01 and p1 is None and p2 is None
    g4, _, p4 = ag._cfg({"beta_z_min_a": 0.1, "sigma_df_fn": _sig01, "observer_prior": None})
    assert g4["beta_z_min_a"] == 0.1 and g4["bulk_z_min_a"] == 8.0 and g4["bulk_min_points"] == 2
    g1["ratios"].append(9.0)  # returned dict is a copy: DEFAULT_CONFIG never mutated by a consumer
    assert ag.DEFAULT_CONFIG["ratios"][-1] == 2.0


def test_config_refuses_mixing_unknowns_and_weakened_bulk_rules():
    bad = [
        {"gp": {}, "beta_z_min_a": 0.1},
        {**ag.DEFAULT_CONFIG, "gp": {"rho_dyn": 0.3}},
        {"case_seed": 10},
        {"gp": {"truth": 1}},
        {"bulk_min_points": 1},
        {"bulk_min_points": True},
        {"bulk_min_points": 2.0},
        {"gp": {"bulk_min_points": 1}},
        {"bulk_z_min_a": 7.9},
        {"gp": {"bulk_z_min_a": 0.1}},
        {"beta_z_min_a": -0.1},
        {"beta_z_min_a": float("nan")},
        {"sigma_df_fn": 0.04},
    ]
    for cfg in bad:
        with pytest.raises(ag.GPPolicyError):
            ag._cfg(cfg)
    assert ag._cfg({"bulk_min_points": 3, "bulk_z_min_a": 10.0})[0]["bulk_min_points"] == 3


def _flat_obs(cols):
    """Analytic public rows (no dynamics or truth simulation): constant df = -0.5/(z+3) Hz, zero phase."""
    out, i = [_reset()], 0
    for x, y, zs in cols:
        for z in zs:
            i += 1
            out.append(ProbeMeasurement(i, 0.05 * i, 0.05, x, y, z, 0.0, -0.5 / (z + 3.0), 40.0, 0.0))
    return out


def test_beta_cut_is_within_site_and_never_relaxes_site_eligibility():
    m = candidate_mesh_43()
    obs = _flat_obs([(float(m[2]), float(m[2]), [29.0, 15.0, 9.0, 3.0, 0.5]),     # 3 settled far points
                     (float(m[30]), float(m[8]), [9.0, 3.0, 1.0, 0.2])])          # 1 settled far point
    gcfg, sig, _ = ag._cfg({**ag.DEFAULT_CONFIG, "beta_z_min_a": 0.1, "sigma_df_fn": _sig01})
    s = ag._Session(obs[0], gcfg, sig)
    s.add_all(obs[1:])
    d = s.arrays()
    assert d["site_bulk_ok"].tolist() == [True, False]
    first = d["sidx"] == 0
    np.testing.assert_array_equal(d["bulk_ok"][first], d["z"][first] >= 0.1)  # all settled z >= 0.1 of site 0
    assert not np.any(d["bulk_ok"][~first])  # the ineligible site never updates beta, whatever the cut
    gcfg8, _, _ = ag._cfg({**ag.DEFAULT_CONFIG, "sigma_df_fn": _sig01})
    s8 = ag._Session(obs[0], gcfg8, sig)
    s8.add_all(obs[1:])
    d8 = s8.arrays()
    np.testing.assert_array_equal(d8["bulk_ok"], (d8["sidx"] == 0) & (d8["z"] >= 8.0))


def test_trace_eig_replay_accepts_flat_config_and_uses_prior_observations_only():
    m = candidate_mesh_43()
    zs = [29.0, 12.0, 6.0, 2.0, 0.5]
    obs = _flat_obs([(float(m[0]), float(m[0]), zs), (float(m[21]), float(m[14]), zs),
                     (float(m[42]), float(m[30]), zs)])
    flat = {**ag.DEFAULT_CONFIG, "sigma_df_fn": _sig01}
    e_flat = ag.predicted_eig_for_trace(obs, config=flat)
    e_nest = ag.predicted_eig_for_trace([dataclasses.asdict(o) for o in obs], config={"gp": {}, "sigma_df_fn": _sig01})
    assert e_flat == e_nest and len(e_flat) == 15 and all(math.isfinite(v) and v >= 0 for v in e_flat)
    later = list(obs)
    for i in range(11, 16):  # change only the last column's measured values
        later[i] = dataclasses.replace(obs[i], frequency_shift_hz=obs[i].frequency_shift_hz - 1.0)
    assert ag.predicted_eig_for_trace(later, config=flat) == e_flat  # step EIG never sees its own column


# ---------------------------------------------------------------- deployed EIG replay (identity with execute)
GRADED_SCAFFOLD = [29.0, 23.0, 19.0, 16.0, 14.0, 12.8, 11.2, 10.1, 9.1, 8.2, 6.5, 4.8, 3.2, 1.8, 0.8, 0.1]


def test_execution_eig_replay_is_identical_to_execute_default_config():
    obs, eig, _recon, _ = _episode()
    replay = ag.predicted_eig_for_execution(obs, config=_cfg())
    assert replay == eig  # bit-identical, 256 values
    assert ag.predicted_eig_for_execution([dataclasses.asdict(o) for o in obs],
                                          config={**ag.DEFAULT_CONFIG, **_cfg()}) == eig  # flat config, dict rows


def test_execution_eig_replay_identity_graded_scaffold_and_guards():
    cfg = {**ag.DEFAULT_CONFIG, "scaffold_levels": GRADED_SCAFFOLD, "beta_z_min_a": 0.1, "sigma_df_fn": _sig01}
    obs, eig, _recon = ag.execute(ag.ARM, _reset(), _toy_measure(noise_sd=0.01, seed=5), config=cfg)
    assert [o.command_z_a for o in obs[1:17]] == GRADED_SCAFFOLD
    replay = ag.predicted_eig_for_execution(obs, config=cfg)
    assert replay == eig and len(replay) == 256
    # causal: changing the values of the last sweep cannot change any EIG (all were logged before it)
    last = list(obs)
    for i in range(250, 257):
        last[i] = dataclasses.replace(obs[i], frequency_shift_hz=obs[i].frequency_shift_hz + 0.7)
    assert ag.predicted_eig_for_execution(last, config=cfg) == eig
    # guards: wrong config (different scaffold), moved sweep site, wrong level, dwell, length, reset
    with pytest.raises(ag.GPPolicyError):
        ag.predicted_eig_for_execution(obs, config=_cfg())
    m = candidate_mesh_43()
    moved = list(obs)
    moved[150] = dataclasses.replace(obs[150], command_x_a=float(m[1]))
    lvl = list(obs)
    lvl[150] = dataclasses.replace(obs[150], command_z_a=obs[150].command_z_a + 0.01)
    dw = list(obs)
    dw[10] = dataclasses.replace(obs[10], dwell_s=0.051)
    rs = list(obs)
    rs[0] = dataclasses.replace(obs[0], command_z_a=28.0)
    for bad in (moved, lvl, dw, rs, obs[:-1]):
        with pytest.raises(ag.GPPolicyError):
            ag.predicted_eig_for_execution(bad, config=cfg)
