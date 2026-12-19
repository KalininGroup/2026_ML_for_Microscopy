"""Zero-seed tests of the Challenge 2.4 L3 (52-parameter) 3D-RK4 module (nominal design and synthetic columns only)."""
import json
import math
import shutil
import sys
from pathlib import Path

import numba
import numpy as np
import pytest

from mic_agent import column_instrument as ci
from mic_agent import column_submission_adapter as adapter
from mic_agent.policies import column_l3 as rk3
from scripts import verify_column_2_4_l3_parity as check


@pytest.fixture(scope='module')
def model():
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(min(24, original))
        yield rk3.L3ColumnModel()
    finally:
        numba.set_num_threads(original)


@pytest.fixture(scope='module')
def design_fisher(model):
    return rk3.build_l3_design(model)


_HAS_EDMORE_ORACLE = check.VENDOR.is_dir() and check.PYTHON.is_file()
_HAS_BWRAP_ISOLATION = (
    _HAS_EDMORE_ORACLE
    and shutil.which('bwrap') is not None
    and not Path(sys.prefix).resolve().is_relative_to(Path('/usr'))
    and not Path(sys.base_prefix).resolve().is_relative_to(Path('/usr'))
)


def test_public_parameters_and_priors(model):
    expected = [(el, p) for el, pars in adapter.HIDDEN_PARAMETERS['L3'].items() for p in pars]
    assert len(expected) == 52 and tuple(expected) == rk3.L3_PARAMS
    scales = [adapter.prior_scale(p, adapter.NOMINAL_GEOMETRY[el]) for el, p in expected]
    np.testing.assert_allclose(model.sp, scales)
    np.testing.assert_allclose(model.physical(np.zeros(52)), model.p0)
    assert len(set(rk3.L1_STATIC_INDEX) | set(rk3.L2_MID_STATIC_INDEX)
               | set(rk3.L3_UPSTREAM_STATIC_INDEX) | set(rk3.HYSTERESIS_INDEX)) == 52
    assert len(rk3.HYSTERESIS_INDEX) == 9


def test_hysteresis_state_machine_and_effective_field(model):
    tracker = rk3.HysteresisTracker()
    cmd = ci._Commands()
    ledger = adapter.NativeCommandLedger()
    seq = [
        ('set_lens', 'c1_lens', 1.15),
        ('set_lens', 'c1_lens', 1.15),
        ('set_lens', 'c1_lens', 0.85),
        ('set_lens', 'c1_lens', 0.85),
        ('set_lens', 'c2_lens', -0.4),
        ('set_lens', 'c2_lens', -0.9),
        ('set_lens', 'objective_lens', 2.4),
        ('set_lens', 'objective_lens', 2.2),
        ('reset_commands', None, None),
        ('set_lens', 'projector_lens_2', 0.7),
        ('reset_commands', None, None),
    ]
    for act, name, val in seq:
        if act == 'set_lens':
            tracker.set_lens(name, val)
            vc = float(np.clip(val, 0.0, 2.0))
            cmd = cmd.after('set_lens', {'name': name, 'excitation': vc})
            ledger = ledger.apply('set_lens', {'name': name, 'excitation': vc})
        else:
            tracker.reset_commands()
            cmd = cmd.after('reset_commands', {})
            ledger = ledger.apply('reset_commands', {})
        for k, lname in enumerate(rk3.ALL_LENSES):
            assert int(tracker.dir[k]) == int(cmd.direction[lname]) == int(ledger.direction[lname])
            assert float(tracker.exc[k]) == pytest.approx(float(cmd.lens[lname]))
            assert float(tracker.exc[k]) == pytest.approx(float(ledger.lens[lname]))

    # Effective magnetic field scales strictly with (1 + dir_sign * hysteresis)
    x = np.zeros(52)
    h_idx = rk3.L3_PARAMS.index(('c1_lens', 'hysteresis'))
    x[h_idx] = 2.0  # hysteresis = 0.004
    fr = rk3.make_frames(2)
    fr['exc'][:, 0] = 1.15
    fr['dir'][0, 0] = 1
    fr['dir'][1, 0] = -1
    lbn = model._pack(fr, np.broadcast_to(x[None, :], (2, 52)), compute_det0=False)[8]
    b_up = lbn[0, 0] * (1.0 - rk3.GK)
    b_dn = lbn[1, 0] * (1.0 - rk3.GK)
    nom_b = model.b_nom[0] * 1.15
    assert b_up == pytest.approx(nom_b * 1.004, rel=1e-12)
    assert b_dn == pytest.approx(nom_b * 0.996, rel=1e-12)


def test_beam_current_normalization_and_crossover_guard(model, monkeypatch):
    rng = np.random.default_rng(11)
    x_pert = np.clip(0.5 * rng.standard_normal(52), -1.5, 1.5)
    for j in rk3.HYSTERESIS_INDEX:
        x_pert[j] = 1.5
    fr0 = rk3.make_frames(3)
    fr0['exc'][1, 0] = 0.85
    fr0['exc'][2, 1] = 1.18
    curs = model.beam_current(fr0, x_pert)
    # Initial command state c_0 MUST always equal 1.0 nA even on perturbed columns (normalization relative to c_0; x).
    assert curs[0] == pytest.approx(rk3.I_NOMINAL_A, rel=1e-12)
    assert curs[1] != pytest.approx(rk3.I_NOMINAL_A, rel=1e-3)
    assert curs[2] != pytest.approx(rk3.I_NOMINAL_A, rel=1e-3)

    # Collapsed gun map triggers STATUS_CROSSOVER and NaN beam_current
    monkeypatch.setattr(model, 'fixed_gun_map', lambda *args: (np.zeros((4, 4)), np.zeros((4, 2))))
    y, d = model.predict(rk3.take_frames(fr0, slice(0, 2)))
    assert np.all(d[:, 0] == rk3.STATUS_CROSSOVER)
    assert np.isnan(y).all()


@pytest.mark.skipif(
    not _HAS_EDMORE_ORACLE,
    reason='External Apache-2.0 EDMORE simulator (tem_twin3) not installed in this environment',
)
def test_nominal_perturbed_rays_beam_current_and_oracle_hysteresis_parity(model, design_fisher):
    fine = rk3.L3ColumnModel(fine=0.5)
    comp = check.parity_check(model, fine, design_fisher)
    assert comp['nominal']['maxima']['specimen_nm'] < 20.0
    assert comp['perturbed']['maxima']['specimen_nm'] < 20.0
    assert comp['nominal_fine_0_5']['maxima']['specimen_nm'] <= comp['nominal']['maxima']['specimen_nm']
    assert comp['nominal']['maxima']['beam_current_rel'] < 1e-3
    assert comp['perturbed']['maxima']['beam_current_rel'] < 1e-3
    assert comp['perturbed']['maxima']['c0_current_rel_err'] < 1e-11
    h_res = check.hysteresis_check(model)
    assert h_res['dir_mismatches'] == 0 and h_res['exc_mismatches'] == 0
    # _solve_nominal_design and RaySim.solve_design agree to ~1.4e-9 T (~4e-10 relative on objective_lens 3.7 T)
    assert h_res['max_peak_field_diff_T'] < 1e-8


def test_crb_52p_saturation_and_paired_tier4_coverage(model, design_fisher):
    fixed = rk3.build_l3_fixed_design(model, n_frames=150)
    tiers_pool, settings_pool, _ = rk3._l3_candidate_settings(model)
    frames_pool = rk3.frames_from_settings(settings_pool)
    assert not np.any(rk3._caustic_mask(frames_pool))
    caustic_test = rk3.make_frames(1)
    caustic_test['exc'][0, rk3.ALL_LENSES.index('diffraction_lens')] = 1.56
    caustic_test['exc'][0, rk3.ALL_LENSES.index('projector_lens_1')] = 1.46
    assert bool(rk3._caustic_mask(caustic_test)[0])
    assert int((tiers_pool == 5).sum()) >= 37

    for des in (design_fisher, fixed):
        n = len(des['frames']['dE'])
        assert n <= 150
        assert rk3.design_cost(des)['full_acquisitions'] <= 53.1
        assert not np.any(rk3._caustic_mask(des['frames']))
        t5_spec = int(((des['tier'] == 5) & (des['frames']['kind'] == rk3.KIND_IN)).sum())
        assert 6 <= t5_spec <= 8
        t4_lenses = {pm[1] for t, pm in zip(des['tier'], des['pair_meta']) if t == 4 and pm is not None}
        assert t4_lenses == set(rk3.ALL_LENSES)
        # Every Tier-4 pair must have symmetric (+1, -1) directions
        by_pid = {}
        for i in np.flatnonzero(des['tier'] == 4):
            pid, lname = des['pair_meta'][int(i)]
            k_idx = rk3.ALL_LENSES.index(lname)
            by_pid.setdefault(pid, []).append(int(des['frames']['dir'][i, k_idx]))
        assert all(sorted(dirs) == [-1, 1] for dirs in by_pid.values())

    frames = design_fisher['frames']
    cur = model.beam_current(frames)
    extra = rk3.radius_mask(design_fisher['tier'], model.predict(frames)[0])
    crb_a = rk3.crb_from_fisher(
        rk3.fisher_information(model, frames, exposure_s=0.01, beam_current_a=cur, extra_mask=extra)['fisher']
    )
    crb_b = rk3.crb_from_fisher(
        rk3.fisher_information(model, frames, exposure_s=5.0, beam_current_a=cur, extra_mask=extra)['fisher']
    )
    assert np.allclose(crb_a['ratio'], crb_b['ratio'])
    assert len(crb_a['ratio']) == 52 and np.isfinite(crb_a['ratio']).all() and (crb_a['ratio'] > 0).all()
    assert crb_a['counts']['well'] >= 30


def test_m15_collective_1z_scan_and_map_tiebreak(model, design_fisher, monkeypatch):
    # Collective 1_z scan escapes a -1.5 mm (-0.75 norm) rigid sliding-column basin back to nominal truth
    t5_idx = np.flatnonzero(design_fisher['tier'] == 5)
    t5_frames = rk3.take_frames(design_fisher['frames'], t5_idx)
    y_nom, _ = model.predict(t5_frames, np.zeros(rk3.N_PAR))
    cur = model.beam_current(t5_frames, np.zeros(rk3.N_PAR))
    cnt = np.minimum(cur * rk3.DEFAULT_EXPOSURE_S / rk3.Q_E, float(rk3.MAX_ELECTRONS)) * np.where(
        t5_frames['kind'] == rk3.KIND_IN, y_nom[:, 7], 1.0,
    )
    m5 = rk3.fit_mask(t5_frames['kind'], include_current=True) & rk3.radius_mask(design_fisher['tier'][t5_idx], y_nom)
    s5 = rk3.obs_sigma(y_nom, t5_frames['kind'], cnt, model.px)
    x_drifted = np.zeros(rk3.N_PAR)
    x_drifted[list(rk3.Z_MM_INDEX)] = -0.75
    starts = rk3.L3RK4InversionPolicy._focus_starts(
        model, t5_frames, y_nom, m5, s5, x_drifted, np.full(rk3.N_PAR, 0.25),
    )
    assert 2 <= len(starts) <= 4
    best_dist_1z = min(float(np.max(np.abs(st[list(rk3.Z_MM_INDEX)]))) for st in starts)
    assert best_dist_1z < 0.08

    # Deterministic MAP Stage-C selection breaks near-ties (< 1e-3 rel map_per_row) by smaller ||x||^2
    fr = design_fisher['frames']
    sel = np.concatenate([np.flatnonzero(design_fisher['tier'] <= 4)[:4], t5_idx[:2]])
    sub_des = {'settings': [design_fisher['settings'][i] for i in sel],
               'frames': rk3.take_frames(fr, sel), 'tier': design_fisher['tier'][sel]}
    y0, _ = model.predict(sub_des['frames'])
    rec = {'taken': np.ones(len(sel), dtype=bool), 'y_obs': y0, 'dir': sub_des['frames']['dir'].copy(),
           'mask': np.ones((len(sel), rk3.N_OBS), dtype=bool), 'counts': np.full(len(sel), 1.0e6)}
    pol = rk3.L3RK4InversionPolicy(max_iters=2)
    full_rows = len(sel) * rk3.N_OBS
    c_calls = {'n': 0}

    def _lm_tie(m, f, y, mk, s, x0, active, **kw):
        n_f = len(y)
        n_rows = int(n_f * rk3.N_OBS)
        if n_f == len(sel) and len(active) == rk3.N_PAR:
            idx_c = c_calls['n']
            c_calls['n'] += 1
            x_cand = np.zeros(rk3.N_PAR)
            # Candidate 1 has nearly identical map_per_row (delta 4e-4 < 1e-3) and smaller ||x||^2
            x_cand[0] = 0.05 if idx_c == 1 else 1.2
            cost_val = (0.5004 if idx_c == 1 else 0.5000) * n_rows
            return {'x': x_cand, 'rows': mk, 'n_rows': n_rows, 'iters': 1, 'converged': True,
                    'cost0': cost_val, 'cost': cost_val, 'chi2': cost_val - float(x_cand @ x_cand),
                    'dropped_derivative_rows': 0, 'stopped_for_time': False}
        return {'x': np.zeros(rk3.N_PAR), 'rows': mk, 'n_rows': n_rows, 'iters': 1, 'converged': True,
                'cost0': 0.1 * n_rows, 'cost': 0.1 * n_rows, 'chi2': 0.1 * n_rows,
                'dropped_derivative_rows': 0, 'stopped_for_time': False}

    def _lap_tie(m, f, y, mk, s, xv):
        n_rows = int(len(y) * rk3.N_OBS)
        return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                'chi2': 0.5 * n_rows, 'sd_rel': np.full(rk3.N_PAR, 0.05), 's_raw': 0.05 * m.sp,
                's_raw_valid': [True] * rk3.N_PAR, 'lambda_min': 2.0, 'condition': 1.0,
                'pred': y0 if n_rows == full_rows else y0[:4], 'rows': mk}

    monkeypatch.setattr(rk3, 'lm_fit', _lm_tie)
    monkeypatch.setattr(rk3, 'laplace_covariance', _lap_tie)
    out = pol.solve_records(model, sub_des, rec)
    assert out['high_magnification_gate']['accepted'] is True
    assert out['high_magnification_gate']['best_start_index'] == 1
    assert out['x'][0] == pytest.approx(0.05)
    assert len(out['frame_records']) == len(sel)
    assert all({'exc', 'dir', 'specimen', 'chi2_frame', 'residual_rms_um'} <= set(r) for r in out['frame_records'])


def test_chi2_rate_a014_mf1_and_policy_guards(model, monkeypatch):
    assert rk3._chi2_rate(0.0, 12) == 0.0
    assert rk3._chi2_rate(None, 12) is None
    assert rk3._chi2_rate(float('nan'), 12) is None
    assert rk3._chi2_rate(float('inf'), 12) is None
    assert rk3._chi2_rate(-1.0, 12) is None
    assert rk3._chi2_rate(5.0, 0) is None

    with pytest.raises(ValueError):
        rk3.L3RK4InversionPolicy(exposure_s=5.001)
    expired = type('Expired', (), {'time_left_s': lambda self: 0.0, 'report': lambda self, **kw: vars(self).update(kw)})()
    assert rk3.L3RK4InversionPolicy()(expired) == {}
    assert not expired.fit_valid and not any(expired.s_raw_valid.values())

    fr = rk3.make_frames(6)
    design = {'frames': fr, 'tier': np.array([0, 2, 3, 4, 4, 5], dtype=np.int64)}
    y0, _ = model.predict(fr)
    rec = {'taken': np.ones(6, dtype=bool), 'y_obs': y0, 'dir': fr['dir'].copy(),
           'mask': np.ones((6, rk3.N_OBS), dtype=bool), 'counts': np.full(6, 1.0e6)}
    pol = rk3.L3RK4InversionPolicy(max_iters=2)

    calls = {'n': 0}

    def _lm_stub(m, f, y, mk, s, x0, active, **kw):
        calls['n'] += 1
        n_rows = int(len(y) * rk3.N_OBS)
        bad = len(active) == rk3.N_PAR and calls['n'] <= 7
        chi2 = (10.0 if bad else 0.5) * n_rows
        return {'x': np.full(rk3.N_PAR, 0.5 if bad else 0.01), 'rows': mk, 'n_rows': n_rows,
                'iters': 1, 'converged': (not bad), 'cost0': chi2, 'cost': chi2, 'chi2': chi2,
                'dropped_derivative_rows': 0, 'stopped_for_time': False}

    def _lap_severe(m, f, y, mk, s, xv):
        n_rows = int(len(y) * rk3.N_OBS)
        chi2 = (2.0 * rk3.TAIL_SEVERE_CHI2 + 5.0) * n_rows
        sd_rel = np.full(rk3.N_PAR, 1e-3)
        sd_rel[0] = 0.5
        return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                'chi2': chi2, 'sd_rel': sd_rel, 's_raw': sd_rel * m.sp,
                's_raw_valid': [True] * rk3.N_PAR, 'lambda_min': 1.0, 'condition': 1.0}

    monkeypatch.setattr(rk3, 'lm_fit', _lm_stub)
    monkeypatch.setattr(rk3, 'laplace_covariance', _lap_severe)
    res_sev = pol.solve_records(model, design, rec)
    assert res_sev['tail_safety']['triggered'] is True
    assert res_sev['tail_safety']['severe_floor_applied'] is True
    expected_scale = res_sev['laplace']['sigma_scale']
    # A014-MF1: widen-only floor never shrinks Birge-scaled s_raw > sp down to sp
    assert res_sev['laplace']['s_raw'][0] == pytest.approx(0.5 * expected_scale * model.sp[0])
    assert res_sev['laplace']['s_raw'][0] > model.sp[0]
    np.testing.assert_allclose(res_sev['laplace']['s_raw'][1:], rk3.TAIL_SEVERE_FLOOR_FRAC * model.sp[1:])

    # Nonfinite chi2 sanitizes to None in report and invalidates sigma
    class _ReportEnv:
        def __init__(self, first_obs):
            self.first_observation = first_obs
            self.reported = {}

        def report(self, **kw):
            self.reported.update(kw)

    pol_call = rk3.L3RK4InversionPolicy(max_iters=2, design=design, model=model)
    monkeypatch.setattr(
        pol_call, '_acquire_design',
        lambda env, des, budget, acq_reserve_s=None: {
            'y_obs': y0, 'mask': rec['mask'], 'dir': fr['dir'], 'counts': rec['counts'], 'taken': rec['taken'],
            'clipped_frames': 0, 'low_count_frames': 0, 'spent': 1.0, 'stop_reason': None,
        },
    )
    first_obs = {
        'summary': {
            'nominal_geometry': adapter.NOMINAL_GEOMETRY,
            'parameter_scales': {
                el: {par: adapter.prior_scale(par, adapter.NOMINAL_GEOMETRY[el]) for par in pars}
                for el, pars in adapter.HIDDEN_PARAMETERS['L3'].items()
            },
            'remaining_acquisitions': 200,
        }
    }

    def _lap_nan(m, f, y, mk, s, xv):
        n_rows = int(len(y) * rk3.N_OBS)
        return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                'chi2': float('nan'), 'sd_rel': np.full(rk3.N_PAR, 0.05), 's_raw': 0.05 * m.sp,
                's_raw_valid': [True] * rk3.N_PAR, 'lambda_min': 1.0, 'condition': 1.0}

    monkeypatch.setattr(rk3, 'laplace_covariance', _lap_nan)
    env_rep = _ReportEnv(first_obs)
    est_bad = pol_call(env_rep)
    assert env_rep.reported['chi2'] is None
    assert env_rep.reported['chi2_per_valid'] is None
    assert env_rep.reported['fit_valid'] is False
    assert env_rep.reported['invalid_reason'] == 'nonfinite_chi2'
    assert all(est_bad[el][par][1] == 0.0 for el, par in rk3.L3_PARAMS)


def test_synthetic_52p_recovery_through_restricted_facade(model, design_fisher, monkeypatch):
    original = rk3.L3RK4InversionPolicy.__call__

    def isolated(self, env):
        assert isinstance(env, adapter.PolicyFacade)
        for attr in ('truth', '_x', '_model', 'seed'):
            assert not hasattr(env, attr)
        return original(self, env)

    monkeypatch.setattr(rk3.L3RK4InversionPolicy, '__call__', isolated)
    res = check.synthetic_recover(1, model, design_fisher)
    assert res['fit_valid'] and res['score']['total'] > 0.85
    assert res['images'] <= 150 and res['acquisitions'] <= 53.1
    assert len(res['s_raw']) == 52 and all(res['s_raw_valid'].values())
    assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in res['s_raw'])
    assert res['hysteresis_norm_mae'] < 0.25


def test_l3_nominal_and_fake_sentinel_smoke(model, design_fisher):
    class _NomEnv:
        def __init__(self):
            self.first_observation = {
                'summary': {
                    'nominal_geometry': adapter.NOMINAL_GEOMETRY,
                    'parameter_scales': {
                        el: {par: adapter.prior_scale(par, adapter.NOMINAL_GEOMETRY[el]) for par in pars}
                        for el, pars in adapter.HIDDEN_PARAMETERS['L3'].items()
                    },
                    'exposure_s': 0.01,
                    'remaining_acquisitions': 200,
                }
            }
            self.reported = {}

        def act(self, *args, **kwargs):
            raise AssertionError('nominal_design must take zero acquisitions')

        def report(self, **kw):
            self.reported.update(kw)

    nenv = _NomEnv()
    est_nom = rk3.nominal_design(nenv)
    assert sum(len(v) for v in est_nom.values()) == 52
    assert nenv.reported['arm'] == 'nominal_design' and nenv.reported['ref_ident_counts'] == {'well': 0, 'coarse': 0, 'not': 52}
    assert callable(rk3.l3_rk4_fixed_sweep) and callable(rk3.l3_rk4_static_fisher) and callable(rk3.solve)

    # Fast SyntheticMockColumn + NativeColumnPolicyEnv restricted facade smoke check
    col = adapter.SyntheticMockColumn('L3', 977, flavor='oracle')
    n_sub = 12
    sub_des = {
        'settings': design_fisher['settings'][:n_sub],
        'frames': rk3.take_frames(design_fisher['frames'], slice(0, n_sub)),
        'tier': design_fisher['tier'][:n_sub],
    }
    res = adapter.run_native_policy(
        lambda fac: rk3.L3RK4InversionPolicy(max_frames=n_sub, max_iters=2, design=sub_des, model=model)(fac),
        adapter.NativeColumnPolicyEnv(col, 'L3', seed=977, max_acquisitions=100),
    )
    assert res.acquisitions == n_sub
    assert sum(len(v) for v in res.estimates.values()) == 52
    assert adapter.validate_submission_payload(
        adapter.build_submission_payload('L3', res.estimates, team='Z2 Probe', seed=977,
                                         acquisitions=res.budget_used, images=res.acquisitions, seconds=1.0)
    )['seed'] == 977


@pytest.mark.slow
@pytest.mark.skipif(
    not _HAS_BWRAP_ISOLATION,
    reason='Requires bubblewrap (bwrap), a virtualenv outside /usr, and the external EDMORE simulator',
)
def test_bwrap_l3_nominal_and_static_fisher_sentinel():
    manifest = ci.ColumnSplitManifest.synthetic('L3', (977,))
    task = ci.ColumnInversionTask(manifest, max_steps=5000, max_acquisitions=150, timeout_s=600.0)
    l3_path = Path(__file__).resolve().parents[1] / 'src/mic_agent/policies/column_l3.py'

    res_nom = ci.run_isolated_column_policy(task, l3_path, 977, entrypoint='nominal_design', timeout_s=180.0)
    assert res_nom.status == 'completed' and res_nom.acquisitions == 0
    assert len(res_nom.score['rows']) == 52 and all(r['error'] is not None for r in res_nom.score['rows'])

    res_fish = ci.run_isolated_column_policy(task, l3_path, 977, entrypoint='solve', timeout_s=600.0)
    assert res_fish.status == 'completed', res_fish.error
    assert res_fish.acquisitions == 150 and res_fish.rejected_calls == 0
    assert len(res_fish.score['rows']) == 52 and all(r['error'] is not None for r in res_fish.score['rows'])
    assert res_fish.policy_report.get('arm') == 'l3_rk4_static_fisher'


def test_saved_l3_parity_receipt_and_public_scan():
    paths = [check.OUT / name for name in ('results.json', 'summary.md', 'NOTES.md')]
    data = json.loads(paths[0].read_text(encoding='utf-8'))
    assert data['real_seeds'] == 0
    assert data['parity']['nominal']['maxima']['specimen_nm'] < 20.0
    assert data['parity']['perturbed']['maxima']['specimen_nm'] < 20.0
    assert data['hysteresis']['dir_mismatches'] == 0 and data['hysteresis']['exc_mismatches'] == 0
    assert [r['synthetic_seed'] for r in data['recovery']] == [0, 1, 2]
    for r in data['recovery']:
        assert r['score']['total'] > 0.85 and r['fit_valid']
        assert len(r['s_raw']) == 52 and all(r['s_raw_valid'].values())
        assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in r['s_raw'])
    eig = data['eigenmodes']
    assert len(eig['low_mag_tiers_0_4']['weakest_8']) == 8
    assert len(eig['full_design_tiers_0_5']['weakest_8']) == 8
    assert 6 <= eig['summary']['n_specimen_in_tier5'] <= 8
    assert eig['summary']['lambda_min_lift_full_over_low'] > 1.0
    assert check.scan(check.FILES + paths) == []
