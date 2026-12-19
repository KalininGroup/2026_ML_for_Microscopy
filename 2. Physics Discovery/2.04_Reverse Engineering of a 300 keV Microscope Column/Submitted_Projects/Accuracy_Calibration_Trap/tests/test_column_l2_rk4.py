"""Zero-seed tests of the Challenge 2.4 L2 (33-parameter) 3D-RK4 module (public nominal design and synthetic columns only)."""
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
from mic_agent.policies import column_l2_rk4 as rk
from scripts import verify_column_2_4_l2_parity as check


@pytest.fixture(scope='module')
def model():
    original = numba.get_num_threads()
    try:
        numba.set_num_threads(min(24, original))
        yield rk.L2ColumnModel()
    finally:
        numba.set_num_threads(original)


@pytest.fixture(scope='module')
def designs(model):
    return rk.build_l1_design(model), rk.build_l2_design(model)


def test_public_parameters_and_priors(model):
    expected = [(el, p) for el, pars in adapter.HIDDEN_PARAMETERS['L2'].items() for p in pars]
    assert len(expected) == 33 and tuple(expected) == rk.L2_PARAMS
    scales = [adapter.prior_scale(p, adapter.NOMINAL_GEOMETRY[el]) for el, p in expected]
    np.testing.assert_allclose(model.sp, scales)
    np.testing.assert_allclose(model.physical(np.zeros(33)), model.p0)
    assert len(rk.L1_INDEX) == 18


_HAS_EDMORE_ORACLE = check.VENDOR.is_dir() and check.PYTHON.is_file()
_HAS_BWRAP_ISOLATION = (
    _HAS_EDMORE_ORACLE
    and shutil.which('bwrap') is not None
    and not Path(sys.prefix).resolve().is_relative_to(Path('/usr'))
    and not Path(sys.base_prefix).resolve().is_relative_to(Path('/usr'))
)


@pytest.mark.skipif(
    not _HAS_EDMORE_ORACLE,
    reason='External Apache-2.0 EDMORE simulator (tem_twin3) not installed in this environment',
)
def test_nominal_rays_and_raster(model, designs):
    comparison = check.parity(model, *designs)
    rows = comparison['rows']
    assert len({json.dumps(r['setting'], sort_keys=True) for r in rows}) >= 15
    assert {r['setting']['specimen'] for r in rows} == {True, False}
    assert {r['setting']['ht'] for r in rows} == {-20., 0., 20.}
    assert {'beam_deflector_upper', 'beam_deflector_lower'} <= {
        k for r in rows for k in r['setting']['deflector']}
    # Require the half-step integrator to resolve the specimen to 10 nm
    # and to improve on the production grid for each peak error.
    fine = check.parity(rk.L2ColumnModel(fine=.5), *designs)
    assert fine['maxima']['specimen_nm'] < 10
    for key, value in fine['maxima'].items():
        assert value < comparison['maxima'][key]
    for row in rows:
        assert row['tilt_urad'] < 6
        assert row['camera_um'] < .1 * model.px * 1e6
        assert row['centroid_um'] < .1 * model.px * 1e6
        assert row['radius_um'] < .05 * model.px * 1e6


def test_mf7_fixed_specimen_launch(model):
    data = check.overlap(model)
    assert data['8.0']['end_mm'] == pytest.approx(894.9)
    assert data['11.0']['end_mm'] == pytest.approx(954.9)
    assert data['8.0']['camera_shift_um'] == 0.
    assert data['11.0']['camera_shift_um'] > .01


def test_slope_block_and_crossover(model, monkeypatch):
    fr = rk.make_frames(2)
    fr['exc'][0, 2] = 0.
    rays = [model.trace_bundle(fr, i, None, model.qu) for i in range(2)]
    blocks = np.array([r['m_ap'][:2, 2:] for r in rays])
    assert not np.array_equal(blocks[0], blocks[1])
    np.testing.assert_allclose(model.predict(fr)[1][:, 1], np.linalg.det(blocks))
    for ray, block in zip(rays, blocks):
        np.testing.assert_allclose(ray['launch'] @ block.T, model.qu * rk.AP_RADIUS_M, atol=1e-14)
    # A collapsed launch map emulates the crossover without searching any column.
    monkeypatch.setattr(model, 'fixed_map', lambda *args: (np.zeros((4, 4)), np.zeros((4, 2))))
    y, d = model.predict(fr)
    assert np.all(d[:, 0] == rk.STATUS_CROSSOVER)
    assert np.isnan(y).all()
    assert not model.trace_bundle(fr, 0, None, model.qu)['alive'].any()


@pytest.mark.parametrize('level,n', [('L1', 18), ('L2', 33)])
def test_crb_and_saturation(model, designs, level, n):
    records = check.bounds(model, designs[int(level == 'L2')], level)
    a, b = records['0.01'], records['5.0']
    assert a['minimum_rays'] == b['minimum_rays'] == 1_000_000
    assert a['cost'] == b['cost']
    assert a['ratio'] == b['ratio']
    ratios = np.array(list(a['ratio'].values()))
    assert len(ratios) == n and np.isfinite(ratios).all() and (ratios > 0).all()
    if level == 'L1':
        assert a['counts']['well'] >= 12
    assert rk.acquisition_cost(5., 8) == pytest.approx(1 / np.sqrt(8))


def test_policy_guards_and_radius():
    with pytest.raises(ValueError):
        rk.L2RK4InversionPolicy(exposure_s=5.001)
    env = type('Expired', (), {'time_left_s': lambda self: 0., 'report': lambda self, **kw: vars(self).update(kw)})()
    assert rk.L2RK4InversionPolicy()(env) == {}
    assert not env.fit_valid and not any(env.s_raw_valid.values())
    y = np.zeros((4, rk.N_OBS))
    y[:, 2] = [7.078e-3, 7.078e-3, .006, np.nan]
    mask = rk.radius_mask([2, 3, 4, 4], y)
    assert mask[:, 2].tolist() == [True, False, True, False]
    assert mask[:, :2].all()
    assert np.isnan(rk.obs_sigma(y, np.zeros(4))[-1, 2])


def test_recovery_through_restricted_facade(model, designs, monkeypatch):
    original = rk.L2RK4InversionPolicy.__call__

    def isolated(self, env):
        assert isinstance(env, adapter.PolicyFacade)
        for attr in ('truth', '_x', '_model', 'seed'):
            assert not hasattr(env, attr)
        return original(self, env)

    monkeypatch.setattr(rk.L2RK4InversionPolicy, '__call__', isolated)
    result = check.recover(2, model, designs[1])
    assert result['fit_valid'] and result['score']['total'] > .85
    assert len(result['s_raw']) == 33 and all(result['s_raw_valid'].values())
    assert all(np.isfinite(v) and v > 0 for v in result['s_raw'])


def test_saved_draws_and_public_scan():
    paths = [check.OUT / k for k in ('summary.md', 'NOTES.md', 'l2_rk4_parity.json')]
    data = json.loads(paths[-1].read_text())
    assert data['real_seeds'] == 0
    assert [r['synthetic_seed'] for r in data['recovery']] == [0, 1, 2]
    for r in data['recovery']:
        assert r['score']['total'] > .85 and r['fit_valid']
        assert all(r['s_raw_valid'].values()) and len(r['s_raw']) == 33
        assert all(np.isfinite(v) and v > 0 for v in r['s_raw'])
    assert check.scan(check.FILES + paths) == []


def test_chi2_rate_a012_guards(model, monkeypatch):
    assert rk._chi2_rate(0.0, 12) == 0.0
    assert rk._chi2_rate(None, 12) is None
    assert rk._chi2_rate(float('nan'), 12) is None
    assert rk._chi2_rate(float('inf'), 12) is None
    assert rk._chi2_rate(-1.0, 12) is None
    assert rk._chi2_rate(5.0, 0) is None

    # Mocked solve_records check: chi2=0.0 stays accepted (not +inf); nonfinite chi2 invalidates sigma (MF-5).
    fr = rk.make_frames(4)
    design = {'frames': fr, 'tier': np.array([0, 2, 4, 4], dtype=np.int64)}
    y0, _ = model.predict(fr)
    rec = {'taken': np.ones(4, dtype=bool), 'y_obs': y0, 'mask': np.ones((4, rk.N_OBS), dtype=bool),
           'counts': np.full(4, 1.0e6)}
    pol = rk.L2RK4InversionPolicy(max_iters=2)

    def _fake_lm(m, f, y, mk, s, x0, active, **kw):
        n_rows = int(len(y) * rk.N_OBS)
        return {'x': np.zeros(rk.N_PAR), 'rows': mk, 'n_rows': n_rows, 'iters': 1, 'converged': True,
                'cost0': 0.0, 'cost': 0.0, 'chi2': 0.0, 'dropped_derivative_rows': 0, 'stopped_for_time': False}

    def _make_lap(chi2_val):
        def _lap(m, f, y, mk, s, xv):
            n_rows = int(len(y) * rk.N_OBS)
            return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                    'chi2': chi2_val, 'sd_rel': np.full(rk.N_PAR, 0.05), 's_raw': 0.05 * m.sp,
                    's_raw_valid': [True] * rk.N_PAR, 'lambda_min': 1.0, 'condition': 1.0}
        return _lap

    monkeypatch.setattr(rk, 'lm_fit', _fake_lm)
    monkeypatch.setattr(rk, 'laplace_covariance', _make_lap(0.0))
    res_zero = pol.solve_records(model, design, rec)
    assert res_zero['high_magnification_gate']['accepted'] is True
    assert res_zero['high_magnification_gate']['chi2_per_row_all'] == 0.0
    assert res_zero['laplace']['fit_valid'] is True
    assert res_zero['laplace']['sigma_scale'] == 1.0

    monkeypatch.setattr(rk, 'laplace_covariance', _make_lap(float('nan')))
    res_nan = pol.solve_records(model, design, rec)
    assert res_nan['laplace']['fit_valid'] is False
    assert res_nan['laplace']['invalid_reason'] == 'nonfinite_chi2'
    assert not any(res_nan['laplace']['s_raw_valid'])
    est_nan = model.vector_to_estimates(res_nan['x'], res_nan['laplace']['s_raw'],
                                        fit_valid=res_nan['laplace']['fit_valid'],
                                        s_raw_valid=res_nan['laplace']['s_raw_valid'])
    assert all(est_nan[el][par][1] == 0.0 for el, par in rk.L2_PARAMS)


def test_blind_tail_safety_recovery_and_severe_floor(model, monkeypatch):
    fr = rk.make_frames(4)
    design = {'frames': fr, 'tier': np.array([0, 1, 2, 3], dtype=np.int64)}
    y0, _ = model.predict(fr)
    rec = {'taken': np.ones(4, dtype=bool), 'y_obs': y0, 'mask': np.ones((4, rk.N_OBS), dtype=bool),
           'counts': np.full(4, 1.0e6)}
    pol = rk.L2RK4InversionPolicy(max_iters=3)
    calls = {'n': 0}

    def _lm_stub(m, f, y, mk, s, x0, active, **kw):
        calls['n'] += 1
        n_rows = int(len(y) * rk.N_OBS)
        is_b3 = len(active) == rk.N_PAR and calls['n'] <= 5
        chi2 = (10.0 if is_b3 else 0.5) * n_rows
        return {'x': np.full(rk.N_PAR, 0.5 if is_b3 else 0.01), 'rows': mk, 'n_rows': n_rows,
                'iters': 1, 'converged': (not is_b3), 'cost0': chi2, 'cost': chi2, 'chi2': chi2,
                'dropped_derivative_rows': 0, 'stopped_for_time': False}

    def _lap_stub(m, f, y, mk, s, xv):
        n_rows = int(len(y) * rk.N_OBS)
        bad = float(np.max(np.abs(xv))) > 0.1
        chi2 = (10.0 if bad else 0.5) * n_rows
        return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                'chi2': chi2, 'sd_rel': np.full(rk.N_PAR, 0.02), 's_raw': 0.02 * m.sp,
                's_raw_valid': [True] * rk.N_PAR, 'lambda_min': 1.0, 'condition': 1.0}

    monkeypatch.setattr(rk, 'lm_fit', _lm_stub)
    monkeypatch.setattr(rk, 'laplace_covariance', _lap_stub)
    res_rec = pol.solve_records(model, design, rec)
    assert res_rec['tail_safety']['triggered'] is True
    assert res_rec['tail_safety']['accepted_fallback'] is True
    assert res_rec['converged'] is True
    assert float(np.max(np.abs(res_rec['x']))) < 0.1

    # Severe persistent misfit (> 2 * TAIL_SEVERE_CHI2) applies uncertainty floor strictly when fit_valid=True,
    # and widens only (never shrinks Birge-scaled s_raw > model.sp down to model.sp).
    def _lap_severe(m, f, y, mk, s, xv):
        n_rows = int(len(y) * rk.N_OBS)
        chi2 = (2.0 * rk.TAIL_SEVERE_CHI2 + 5.0) * n_rows
        sd_rel = np.full(rk.N_PAR, 1e-3)
        sd_rel[0] = 0.5  # with Birge scale ~ 5.385, scaled s_raw[0] exceeds model.sp[0]
        return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                'chi2': chi2, 'sd_rel': sd_rel, 's_raw': sd_rel * m.sp,
                's_raw_valid': [True] * rk.N_PAR, 'lambda_min': 1.0, 'condition': 1.0}

    monkeypatch.setattr(rk, 'laplace_covariance', _lap_severe)
    res_sev = pol.solve_records(model, design, rec)
    assert res_sev['tail_safety']['severe_floor_applied'] is True
    expected_scale = res_sev['laplace']['sigma_scale']
    assert res_sev['laplace']['s_raw'][0] == pytest.approx(0.5 * expected_scale * model.sp[0])
    assert res_sev['laplace']['s_raw'][0] > model.sp[0]
    assert res_sev['laplace']['sd_rel'][0] == pytest.approx(0.5 * expected_scale)
    np.testing.assert_allclose(res_sev['laplace']['s_raw'][1:], rk.TAIL_SEVERE_FLOOR_FRAC * model.sp[1:])

    # A014-MF1: __call__ must sanitize nonfinite chi2 (NaN / +inf) to None in env.report(...)
    class _ReportEnv:
        def __init__(self, first_obs):
            self.first_observation = first_obs
            self.reported = {}

        def report(self, **kw):
            self.reported.update(kw)

    pol_call = rk.L2RK4InversionPolicy(max_iters=2, design=design, model=model)
    monkeypatch.setattr(
        pol_call, '_acquire_design',
        lambda env, des, budget, acq_reserve_s=None: {
            'y_obs': y0, 'mask': rec['mask'], 'counts': rec['counts'], 'taken': rec['taken'],
            'clipped_frames': 0, 'low_count_frames': 0, 'spent': 1.0, 'stop_reason': None,
        },
    )
    first_obs = {
        'summary': {
            'nominal_geometry': adapter.NOMINAL_GEOMETRY,
            'parameter_scales': {
                el: {par: adapter.prior_scale(par, adapter.NOMINAL_GEOMETRY[el]) for par in pars}
                for el, pars in adapter.HIDDEN_PARAMETERS['L2'].items()
            },
            'remaining_acquisitions': 140,
        }
    }
    for bad_chi2 in (float('nan'), float('inf')):
        def _lap_nonfinite(m, f, y, mk, s, xv, c2=bad_chi2):
            n_rows = int(len(y) * rk.N_OBS)
            return {'fit_valid': True, 'invalid_reason': None, 'n_rows': n_rows, 'dropped_derivative_rows': 0,
                    'chi2': c2, 'sd_rel': np.full(rk.N_PAR, 0.05), 's_raw': 0.05 * m.sp,
                    's_raw_valid': [True] * rk.N_PAR, 'lambda_min': 1.0, 'condition': 1.0}

        monkeypatch.setattr(rk, 'laplace_covariance', _lap_nonfinite)
        env_rep = _ReportEnv(first_obs)
        est_bad = pol_call(env_rep)
        assert env_rep.reported['chi2'] is None
        assert env_rep.reported['chi2_per_valid'] is None
        assert env_rep.reported['fit_valid'] is False
        assert env_rep.reported['invalid_reason'] == 'nonfinite_chi2'
        assert all(est_bad[el][par][1] == 0.0 for el, par in rk.L2_PARAMS)


def test_l2_fixed_design_and_entrypoints(model, designs):
    fixed = rk.build_l2_fixed_design(model, n_frames=140)
    assert len(fixed['settings']) == 140
    assert fixed['robust_fraction'] is None
    assert fixed['settings'] != designs[1]['settings']
    assert set(fixed['tier'].tolist()) >= {0, 1, 2, 3, 4}

    class _NominalEnv:
        def __init__(self):
            self.first_observation = {
                'summary': {
                    'nominal_geometry': adapter.NOMINAL_GEOMETRY,
                    'parameter_scales': {
                        el: {par: adapter.prior_scale(par, adapter.NOMINAL_GEOMETRY[el]) for par in pars}
                        for el, pars in adapter.HIDDEN_PARAMETERS['L2'].items()
                    },
                    'exposure_s': 0.01,
                    'remaining_acquisitions': 140,
                }
            }
            self.reported = {}

        def act(self, *args, **kwargs):  # pragma: no cover - must never acquire
            raise AssertionError('nominal_design must take zero acquisitions')

        def report(self, **kw):
            self.reported.update(kw)

    nenv = _NominalEnv()
    est_nom = rk.nominal_design(nenv)
    assert sum(len(v) for v in est_nom.values()) == 33
    assert nenv.reported['arm'] == 'nominal_design'
    assert nenv.reported['fit_valid'] is True and nenv.reported['ref_ident_counts'] == {'well': 0, 'coarse': 0, 'not': 33}
    assert callable(rk.l2_rk4_fixed_sweep) and callable(rk.l2_rk4_static_fisher) and callable(rk.solve)


@pytest.mark.slow
@pytest.mark.skipif(
    not _HAS_BWRAP_ISOLATION,
    reason='Requires bubblewrap (bwrap), a virtualenv outside /usr, and the external EDMORE simulator',
)
def test_bwrap_l2_nominal_and_static_fisher_sentinel():
    manifest = ci.ColumnSplitManifest.synthetic('L2', (977,))
    task = ci.ColumnInversionTask(manifest, max_steps=5000, max_acquisitions=140, timeout_s=600.0)
    l2_path = Path(__file__).resolve().parents[1] / 'src/mic_agent/policies/column_l2_rk4.py'

    res_nom = ci.run_isolated_column_policy(task, l2_path, 977, entrypoint='nominal_design', timeout_s=180.0)
    assert res_nom.status == 'completed' and res_nom.acquisitions == 0
    assert len(res_nom.score['rows']) == 33 and all(r['error'] is not None for r in res_nom.score['rows'])

    res_fish = ci.run_isolated_column_policy(task, l2_path, 977, entrypoint='l2_rk4_static_fisher', timeout_s=600.0)
    assert res_fish.status == 'completed', res_fish.error
    assert res_fish.acquisitions == 140 and res_fish.rejected_calls == 0
    assert len(res_fish.score['rows']) == 33 and all(r['error'] is not None for r in res_fish.score['rows'])
    assert res_fish.policy_report.get('arm') == 'l2_rk4_static_fisher'
    assert res_fish.policy_report.get('n_frames') == 140
    assert 'time_left_s' in dir(ci._PolicyEnv)
    assert set(ci.POLICY_ALLOWED_PACKAGES) == {'numpy', 'scipy', 'numba', 'llvmlite'}
