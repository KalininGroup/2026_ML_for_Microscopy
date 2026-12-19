"""SPEC-2.4-L3-04: native organiser submission adapter, mock backends only (no real column is ever opened)."""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from urllib.error import URLError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import mic_agent.column_submission_adapter as adapter
from mic_agent.column_instrument import HIDDEN_PARAMETERS, LENSES, NOMINAL_GEOMETRY, _Commands, prior_scale
from mic_agent.column_submission_adapter import (
    DEFAULT_BUDGET,
    EXPECTED_PARAMETER_COUNTS,
    AdapterConfigError,
    NativeAdapterError,
    NativeColumnPolicyEnv,
    NativeCommandLedger,
    PolicyFacade,
    SeedGuardError,
    SubmissionValidationError,
    SyntheticMockColumn,
    build_submission_payload,
    check_client_timeout,
    classify_seed,
    cost,
    count_label_disagreements,
    derive_identifiability,
    guard_seed,
    identifiability_label,
    load_policy_entrypoint,
    nominal_prior_baseline,
    open_native_backend,
    public_nominal_geometry,
    read_backend_identity,
    run_native_policy,
    validate_submission_payload,
)

REPO = Path(__file__).resolve().parents[1]
CANARY_SEED = 987_654_321
FORBIDDEN = {'truth', 'seed'}                   # public names an adapter could reach for


class SpyColumn(SyntheticMockColumn):
    """Synthetic backend that records any touch of seed / truth and plants a canary seed in every reply."""

    def __init__(self, level, flavor, seed=CANARY_SEED, **kw):
        object.__setattr__(self, 'touched', set())
        object.__setattr__(self, 'acquire_kwargs', [])
        super().__init__(level, seed, flavor=flavor, **kw)

    def __getattribute__(self, name):
        if name in FORBIDDEN:
            object.__getattribute__(self, 'touched').add(name)
        return object.__getattribute__(self, name)

    def truth(self):                              # present on all three upstream backends
        raise AssertionError('truth() must never be called')

    def acquire(self, *args, **kwargs):
        object.__getattribute__(self, 'acquire_kwargs').append((args, dict(kwargs)))
        return super().acquire(*args, **kwargs)


def _env(col, level, **kw):
    return NativeColumnPolicyEnv(col, level, seed=col._seed, **kw)


def _walk_text(obj) -> str:
    """JSON-ish text of everything except numpy arrays (images may contain any number)."""
    def strip(o):
        if isinstance(o, dict):
            return {str(k): strip(v) for k, v in o.items() if k != 'arrays'}
        if isinstance(o, (list, tuple)):
            return [strip(v) for v in o]
        if isinstance(o, np.ndarray):
            return 'array'
        return o
    return json.dumps(strip(obj), default=str)


def _exercise(env):
    """A small policy: commands, acquisitions, reset; returns every reply it saw."""
    seen = [env.first_observation]
    seen.append(env.act('set_lens', name='projector_lens_2', excitation=1.2))
    seen.append(env.act('set_deflector', name='image_deflector_upper', x=2.0, y=-1.0))
    seen.append(env.act('set_specimen', inserted=False))
    seen.append(env.act('set_ht_offset', volts=10.0))
    seen.append(env.act('acquire', exposure_s=0.01, binning=8))
    seen.append(env.act('reset_commands'))
    seen.append(env.act('acquire'))
    return seen


# ---------------------------------------------------------------- SPEC-2.4-L3-04 contract across backends
@pytest.mark.parametrize('flavor', ['oracle', 'client', 'control'])
def test_native_adapter_contract_with_mocks(flavor):
    col = SpyColumn('L3', flavor)
    env = _env(col, 'L3')
    facade = env.facade()
    seen = _exercise(facade)
    assert all(r['ok'] for r in seen[1:]), [r['error'] for r in seen[1:] if not r['ok']]
    # never seed / truth attributes, never a seed keyword into acquire, and no canary anywhere the policy looked
    assert col.touched == set()
    assert all(set(kw) <= {'exposure_s', 'binning'} for _, kw in col.acquire_kwargs)
    text = _walk_text(seen)
    assert str(CANARY_SEED) not in text and 'synthetic seed' not in text
    # nominal stripped to the public table
    assert facade.first_observation['summary']['nominal_geometry'] == NOMINAL_GEOMETRY
    assert 'peak_field_T_at_1' not in text and 'objective_aperture' not in text and 'diameter_um' not in text
    # rule 1: setter returns ignored; state comes from the ledger (control flavor returns a full state dict)
    last = seen[-2]
    assert set(last['state']) == {'lens_excitation', 'lens_direction', 'deflector', 'specimen_inserted',
                                  'ht_offset_V', 'acquisitions_used', 'remaining_acquisitions'}
    assert last['state']['lens_excitation'] == col.lens and last['state']['lens_direction'] == col.lens_dir
    # rule 2: reset_commands -> exactly one col.reset()
    assert col.calls.count('reset') == 1
    # rule 3: budget from info() or the 3000 fallback
    assert facade.first_observation['summary']['remaining_acquisitions'] == DEFAULT_BUDGET
    assert env.acquisitions_used == 2 and env.reconcile() == 2
    frame = seen[-1]
    assert frame['image_key'] == 'camera' and frame['arrays']['camera'].dtype == np.dtype('<u4')
    assert frame['arrays']['camera'].flags.writeable
    assert set(frame['summary']) >= {'pixel_size_m', 'beam_current_A', 'electrons', 'total_counts', 'quality_ok'}
    assert 'note' not in frame['summary']


def test_policy_facade_is_restricted():
    col = SpyColumn('L1', 'control')
    env = _env(col, 'L1')
    facade = env.facade()
    assert isinstance(facade, PolicyFacade)
    public = {n for n in dir(facade) if not n.startswith('_')}
    assert public == {'first_observation', 'act', 'timed', 'report', 'time_left_s'}
    for name in ('_call', 'truth', 'seed', 'state', 'reconcile', 'policy_report', 'timings', 'task', '__dict__',
                 '_NativeColumnPolicyEnv__col', '_NativeColumnPolicyEnv__seed', 'col', 'env'):
        assert not hasattr(facade, name), name
    with pytest.raises(AttributeError):
        facade.first_observation = {}
    with pytest.raises(AttributeError):
        facade.extra = 1
    referents = gc.get_referents(facade)
    assert not any(r is env or r is col for r in referents)
    assert all(isinstance(r, (int, dict, type)) for r in referents)
    assert all(m.__closure__ is None for m in (PolicyFacade.act, PolicyFacade.report))
    assert repr(facade) == 'PolicyFacade()'
    with facade.timed('design_s'):
        facade.report(note='x')
    assert env.policy_report == {'note': 'x'} and env.timings['design_s'] >= 0.0
    env.close()
    with pytest.raises(NativeAdapterError, match='closed'):
        facade.act('acquire')


def test_info_guard_and_budget_sources():
    assert not hasattr(SpyColumn('L1', 'oracle'), 'info')
    assert _env(SpyColumn('L1', 'client', budget=500), 'L1').max_acquisitions == 500
    env = _env(SpyColumn('L1', 'client', budget=None), 'L1', max_acquisitions=112)
    assert env.max_acquisitions == 112 and env.task['max_acquisitions'] == 112
    assert _env(SpyColumn('L1', 'oracle'), 'L1').max_acquisitions == DEFAULT_BUDGET


def test_public_nominal_strips_and_verifies():
    raw = SyntheticMockColumn('L3', 1).nominal()
    assert 'peak_field_T_at_1' in raw['objective_lens']
    out = public_nominal_geometry(raw)
    assert out == NOMINAL_GEOMETRY and all('peak_field_T_at_1' not in v for v in out.values())
    raw['c2_lens']['z_mm'] += 0.5                 # an as-built value slipping in
    with pytest.raises(NativeAdapterError):
        public_nominal_geometry(raw)


def test_hidden_parameter_level_mismatch_and_non_nominal_start():
    col = SyntheticMockColumn('L1', 1)
    col.hidden_parameters = lambda: {k: list(v) for k, v in HIDDEN_PARAMETERS['L2'].items()}   # L1 id, L2 hidden set
    with pytest.raises(NativeAdapterError, match='hidden parameters'):
        _env(col, 'L1')
    col = SyntheticMockColumn('L1', 1)
    col.set_lens('c3_lens', 1.3)
    with pytest.raises(NativeAdapterError, match='nominal commands'):
        _env(col, 'L1')


# ---------------------------------------------------------------- MF-2 / SF-1: identity and counters
class _IdentityColumn(SyntheticMockColumn):
    """Client-flavoured mock whose info() / state() can be made to lie or omit fields."""

    def __init__(self, level, seed, *, info_patch=None, state_patch=None, info_drop=(), state_drop=()):
        super().__init__(level, seed, flavor='client')
        self.info_patch, self.state_patch = info_patch or {}, state_patch or {}
        self.info_drop, self.state_drop = info_drop, state_drop

    def _info(self):
        out = {**super()._info(), **self.info_patch}
        return {k: v for k, v in out.items() if k not in self.info_drop}

    def state(self):
        out = {**super().state(), **self.state_patch}
        return {k: v for k, v in out.items() if k not in self.state_drop}


def test_identity_cross_check_info_and_state():
    assert read_backend_identity(_IdentityColumn('L2', 60))['seed'] == 60
    cases = [
        dict(info_patch={'seed': 61}),                              # info and state disagree on seed
        dict(info_patch={'level': 'L3'}),                           # ... on level
        dict(info_patch={'acquisitions': 4}),                       # ... on the counter
        dict(state_drop=('seed',)),                                 # state cannot confirm the seed
        dict(state_drop=('level',)),
        dict(state_drop=('acquisitions',)),                         # missing counter
        dict(state_patch={'seed': True}),
        dict(info_patch={'budget': -1}),
    ]
    for kw in cases:
        with pytest.raises(NativeAdapterError):
            read_backend_identity(_IdentityColumn('L2', 60, **kw))
    # info() omits the seed while state() reports a burned / different one: the requested seed is not trusted
    col = _IdentityColumn('L2', 3, info_drop=('seed',))
    with pytest.raises(NativeAdapterError, match='different level or column'):
        NativeColumnPolicyEnv(col, 'L2', seed=60)
    with pytest.raises(NativeAdapterError, match='different level or column'):
        NativeColumnPolicyEnv(_IdentityColumn('L2', 60), 'L1', seed=60)


class _NullInfo(SyntheticMockColumn):
    """Implements info() but returns None / a non-mapping: must fail closed, not fall back to the oracle path."""

    def __init__(self, reply=None):
        super().__init__('L1', 60, flavor='client')
        self.reply = reply
        self.info = lambda: self.reply


@pytest.mark.parametrize('reply', [None, [], 'L1', 0], ids=['none', 'list', 'str', 'zero'])
def test_callable_info_returning_non_mapping_fails_closed(reply):
    col = _NullInfo(reply)
    with pytest.raises(NativeAdapterError, match='unverifiable'):
        read_backend_identity(col)
    with pytest.raises(NativeAdapterError):
        NativeColumnPolicyEnv(col, 'L1', seed=60)
    fake = _FakeModules()
    fake.mods['mlm3.column_oracle.client'] = SimpleNamespace(
        ColumnClient=lambda host, port, timeout: SimpleNamespace(timeout=timeout, info=lambda: reply,
                                                                 state=SyntheticMockColumn('L1', 60).state))
    with pytest.raises(NativeAdapterError, match='unverifiable'):
        open_native_backend('client', 'L1', None, allow_practice_seed=True, import_module=fake)
    # an absent info attribute (ColumnOracle) is the only case that skips info()
    assert read_backend_identity(SyntheticMockColumn('L1', 60))['budget'] == DEFAULT_BUDGET


@pytest.mark.parametrize('kw', [
    dict(state_patch={'acquisitions': False}),
    dict(state_patch={'seed': 10.0}),
    dict(state_patch={'level': None}),
    dict(info_patch={'acquisitions': False}),                   # False == 0 must not pass as the counter
    dict(info_patch={'seed': 10.0}),                            # 10.0 == 10 must not pass as the seed
    dict(info_patch={'seed': True}, state_patch={'seed': 1}),   # True == 1
    dict(info_patch={'budget': True}),
    dict(info_patch={'budget': 0.0}),
    dict(info_patch={'level': ['L1']}),
], ids=['state_bool_counter', 'state_float_seed', 'state_no_level', 'info_bool_counter', 'info_float_seed',
        'info_bool_seed', 'bool_budget', 'zero_budget', 'list_level'])
def test_identity_fields_need_exact_types(kw):
    seed = 1 if kw.get('state_patch', {}).get('seed') == 1 else 10
    col = _IdentityColumn('L1', seed, **kw)
    with pytest.raises(NativeAdapterError):
        read_backend_identity(col)
    with pytest.raises(NativeAdapterError):
        NativeColumnPolicyEnv(col, 'L1', seed=seed)


def test_stale_starts():
    col = SyntheticMockColumn('L3', 1, flavor='client')
    col.acquire()
    with pytest.raises(NativeAdapterError, match='hysteresis'):
        _env(col, 'L3')
    col = SyntheticMockColumn('L1', 1, flavor='client', budget=10)
    col.acquire()
    env = _env(col, 'L1')
    assert env.max_acquisitions == 9 and env.warnings
    env.act('acquire')
    assert env.reconcile() == 1


# ---------------------------------------------------------------- L3 hysteresis
def test_l3_lens_dir_transitions_and_reset():
    col = SpyColumn('L3', 'control')
    env = _env(col, 'L3', out_of_range='clip')

    def dirs():
        return env.state()['lens_direction']

    n = 'objective_lens'
    assert dirs()[n] == 1                                     # init: ascending
    env.act('set_lens', name=n, excitation=0.9)
    assert dirs()[n] == -1                                    # descending
    env.act('set_lens', name=n, excitation=0.9)
    assert dirs()[n] == -1                                    # equal keeps
    env.act('set_lens', name=n, excitation=1.0)
    assert dirs()[n] == 1                                     # ascending
    env.act('set_lens', name=n, excitation=1.1)
    env.act('set_lens', name=n, excitation=1.0)
    assert dirs()[n] == -1                                    # 1.1 -> 1.0 descending, now at 1.0
    env.act('reset_commands')
    assert dirs()[n] == -1                                    # already at 1.0: reset keeps the branch
    env.act('set_lens', name='c1_lens', excitation=2.5)       # clipped to 2.0, rising
    assert env.state()['lens_excitation']['c1_lens'] == 2.0 and dirs()['c1_lens'] == 1
    env.act('set_lens', name='c1_lens', excitation=1.5)
    env.act('set_lens', name='c1_lens', excitation=3.0)       # clipped 2.0 again after a fall -> rising
    env.act('set_lens', name='c1_lens', excitation=2.7)       # clip to 2.0 == 2.0: keeps +1
    assert dirs()['c1_lens'] == 1
    env.act('set_lens', name='c2_lens', excitation=-1.0)      # clipped to 0.0, falling
    env.act('set_lens', name='c2_lens', excitation=-0.5)      # equal at 0.0: keeps -1
    assert dirs()['c2_lens'] == -1
    env.act('set_lens', name='c3_lens', excitation=0.8)
    env.act('reset_commands')                                 # 0.8 -> 1.0 rising; 2.0 -> 1.0 falling
    assert dirs()['c3_lens'] == 1 and dirs()['c1_lens'] == -1 and dirs()['c2_lens'] == 1
    assert dirs() == col.lens_dir and env.state()['lens_excitation'] == col.lens
    assert col.calls.count('reset') == 2


def test_reject_mode_refuses_out_of_range_without_touching_backend():
    col = SpyColumn('L3', 'oracle')
    env = _env(col, 'L3')
    r = env.act('set_lens', name='c1_lens', excitation=2.5)
    assert not r['ok'] and 'out of range' in r['error'] and 'set_lens' not in col.calls
    assert env.rejected_calls == 1 and env.state()['lens_direction']['c1_lens'] == 1


def test_ledger_parity_with_column_instrument_commands():
    rng = random.Random(7)
    ledger, ref, col = NativeCommandLedger(), _Commands(), SyntheticMockColumn('L3', 1)
    for _ in range(400):
        if rng.random() < 0.7:
            name, v = rng.choice(LENSES), rng.choice([0.0, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, round(rng.uniform(0, 2), 2)])
            action, p = 'set_lens', {'name': name, 'excitation': v}
            col.set_lens(name, v)
        else:
            action, p = 'reset_commands', {}
            col.reset()
        ledger, ref = ledger.apply(action, p), ref.after(action, p)
        assert ledger.public() == ref.public()
        assert ledger.direction == col.lens_dir and ledger.lens == col.lens
        assert ledger.matches_backend_state(col.state())


# ---------------------------------------------------------------- budget and step caps
def test_acquisition_budget_cap():
    env = _env(SpyColumn('L1', 'client', budget=3000), 'L1', max_acquisitions=1.5)
    assert [env.act('acquire', binning=4)['ok'] for _ in range(4)] == [True, True, True, False]
    r = env.act('acquire')
    assert 'budget is spent' in r['error'] and env.acquisitions_used == 3 and env.reconcile() == 3
    with pytest.raises(ValueError):
        _env(SyntheticMockColumn('L1', 1), 'L1', max_acquisitions=3001)


def test_backend_budget_below_requested_cap():
    assert _env(SpyColumn('L1', 'client', budget=2), 'L1', max_acquisitions=100).max_acquisitions == 2


def test_step_cap_supports_5000_and_refuses_beyond():
    env = _env(SyntheticMockColumn('L3', 1), 'L3')
    assert env.max_steps == 5000 and env.task['max_steps'] == 5000
    for _ in range(5000):
        assert env.act('set_specimen', inserted=True)['ok']
    r = env.act('set_specimen', inserted=True)
    assert not r['ok'] and r['error'] == 'step budget spent'
    small = _env(SyntheticMockColumn('L1', 1), 'L1', max_steps=2)
    assert [small.act('reset_commands')['ok'] for _ in range(3)] == [True, True, False]


# ---------------------------------------------------------------- fail-closed backend handling (MF-1, SF-2..SF-4)
class _Frame(SyntheticMockColumn):
    def __init__(self, mutate):
        super().__init__('L1', 1)
        self.mutate = mutate

    def acquire(self, exposure_s=0.01, binning=8):
        r = super().acquire(exposure_s, binning)
        self.mutate(r)
        return r


@pytest.mark.parametrize('mutate', [
    lambda r: r.__setitem__('image', r['image'][:-1]),
    lambda r: r.__setitem__('exposure_s', r['exposure_s'] * 2),
    lambda r: r.pop('exposure_s'),
    lambda r: r.pop('binning'),
    lambda r: r.__setitem__('binning', 4),
    lambda r: r.__setitem__('binning', 8.0),
    lambda r: r.__setitem__('image', r['image'].astype(np.float64)),
    lambda r: r.__setitem__('image', r['image'].astype(np.int64) + 2 ** 33),
    lambda r: r.__setitem__('image', r['image'].astype(np.int64) - 60),
    lambda r: r.__setitem__('electrons', math.nan),
], ids=['shape', 'exposure', 'no_exposure', 'no_binning', 'binning', 'float_binning', 'float_image',
        'over_uint32', 'negative', 'nan'])
def test_malformed_frames_void(mutate):
    env = _env(_Frame(mutate), 'L1')
    with pytest.raises(NativeAdapterError, match='malformed frame'):
        env.act('acquire')
    assert env.void
    with pytest.raises(NativeAdapterError):
        env.act('reset_commands')


class _Raising(SyntheticMockColumn):
    def set_ht_offset(self, volts):
        raise RuntimeError('/secret/host/path seed=123')


class _Ignoring(SyntheticMockColumn):
    def set_ht_offset(self, volts):                     # "succeeds" but applies nothing
        return self._ret(volts)


def test_backend_exception_voids_without_context_leak():
    env = _env(_Raising('L1', 1), 'L1')
    facade = env.facade()
    with pytest.raises(NativeAdapterError) as info:
        facade.act('set_ht_offset', volts=5.0)
    err = info.value
    assert err.__context__ is None and err.__cause__ is None
    assert '/secret' not in str(err) and '123' not in str(err)
    assert env.void and env.state()['ht_offset_V'] == 0.0         # ledger not committed
    with pytest.raises(NativeAdapterError):
        facade.act('acquire')


def test_command_confirmed_by_independent_state():
    env = _env(_Ignoring('L1', 1), 'L1')
    with pytest.raises(NativeAdapterError, match='disagrees with the command ledger') as info:
        env.act('set_ht_offset', volts=5.0)
    assert info.value.__context__ is None and env.void and env.state()['ht_offset_V'] == 0.0


class _Timeout(SyntheticMockColumn):
    def __init__(self, charge_first):
        super().__init__('L1', 1, flavor='client')
        self.charge_first = charge_first

    def acquire(self, exposure_s=0.01, binning=8):
        if self.charge_first:
            self.acquisitions += 1                        # the server charged the frame, then the reply timed out
        raise TimeoutError('timed out talking to http://10.0.0.1:8790')


@pytest.mark.parametrize('charge_first', [False, True], ids=['before_charge', 'after_charge'])
def test_timeout_before_and_after_charging(charge_first):
    col = _Timeout(charge_first)
    env = _env(col, 'L1')
    with pytest.raises(NativeAdapterError) as info:
        env.act('acquire')
    assert info.value.__context__ is None and info.value.__cause__ is None and '10.0.0.1' not in str(info.value)
    assert env.void and env.acquisitions_used == 1           # charged before the call: only over-counts
    assert col.acquisitions == (1 if charge_first else 0)
    with pytest.raises(NativeAdapterError):
        env.reconcile()                                       # a void session is never reconciled into a file


def test_acquire_seed_override_is_rejected():
    col = SpyColumn('L1', 'oracle')
    env = _env(col, 'L1')
    r = env.act('acquire', seed=5)
    assert not r['ok'] and 'unexpected field' in r['error'] and 'acquire' not in col.calls
    assert env.acquisitions_used == 0 and not env.void


def test_reconcile_detects_ghost_acquisitions():
    col = SyntheticMockColumn('L1', 1, flavor='client')
    env = _env(col, 'L1')
    env.act('acquire')
    col.acquisitions += 1                                     # a frame the ledger never saw
    with pytest.raises(NativeAdapterError, match='counts differ'):
        env.reconcile()
    col = SyntheticMockColumn('L1', 1, flavor='client')
    env = _env(col, 'L1')
    col.acquisitions += 1
    with pytest.raises(NativeAdapterError, match='counter'):
        env.act('reset_commands')                             # caught at the next independent state() read


def test_run_native_policy_refuses_swallowed_failures():
    def swallowing(env):
        try:
            env.act('set_ht_offset', volts=5.0)
        except NativeAdapterError:
            pass
        return {}
    with pytest.raises(NativeAdapterError, match='stopped'):
        run_native_policy(swallowing, _env(_Raising('L1', 1), 'L1'))


# ---------------------------------------------------------------- calibration and identifiability (MF-3)
def _raw_estimates(level, ratio=0.05):
    return {el: {p: [NOMINAL_GEOMETRY[el].get(p, 0.002), ratio * prior_scale(p, NOMINAL_GEOMETRY[el])] for p in ps}
            for el, ps in HIDDEN_PARAMETERS[level].items()}


def test_identifiability_thresholds():
    assert [identifiability_label(r) for r in (0.0, 0.0999, 0.10, 0.4999, 0.50, 3.0, math.nan, math.inf)] == \
        ['well', 'well', 'coarse', 'coarse', 'not', 'not', 'not', 'not']


def test_c_cal_scales_sigma_and_identifiability():
    raw = _raw_estimates('L2', ratio=0.08)                    # s_raw/p = 0.08 -> well; 2.0 * 0.08 = 0.16 would be coarse
    raw['c3_lens']['z_mm'][1] = 0.3 * 2.0                     # coarse
    payload = build_submission_payload('L2', raw, team='t', seed=50, acquisitions=10, c_cal=2.0)
    assert payload['estimates']['c3_lens']['gain'][1] == pytest.approx(2.0 * 0.08 * 0.05)
    assert payload['estimates']['c3_lens']['z_mm'][1] == pytest.approx(2.0 * 0.6)
    labels = payload['identifiability']
    assert labels['c3_lens.gain'] == 'coarse' and labels['c3_lens.z_mm'] == 'not'
    assert labels == derive_identifiability(payload['estimates'], 'L2')
    assert payload['estimates']['c3_lens']['gain'][0] == raw['c3_lens']['gain'][0]
    for bad in (0.99, math.nan, math.inf, -1.0):
        with pytest.raises(SubmissionValidationError):
            build_submission_payload('L2', raw, team='t', seed=50, acquisitions=10, c_cal=bad)


def test_policy_labels_cannot_override_raw_ratios():
    raw = _raw_estimates('L1', ratio=0.05)
    with pytest.raises(TypeError):                            # no route for policy labels into the payload
        build_submission_payload('L1', raw, team='t', seed=1, acquisitions=0, identifiability={})

    def lying_policy(env):
        env.report(ref_identifiability={k: 'not' for k in derive_identifiability(raw, 'L1')})
        return raw
    result = run_native_policy(lying_policy, _env(SyntheticMockColumn('L1', 1), 'L1'))
    payload = build_submission_payload('L1', result.estimates, team='t', seed=1, acquisitions=result.acquisitions)
    assert set(payload['identifiability'].values()) == {'well'}
    assert count_label_disagreements(result.policy_report['ref_identifiability'], payload['identifiability']) == 18
    assert count_label_disagreements(None, payload['identifiability']) == 0


def test_build_refuses_bad_raw_estimates():
    raw = _raw_estimates('L1')
    raw['diffraction_lens']['gain'][1] = 0.0
    with pytest.raises(SubmissionValidationError, match='sigma must be > 0'):
        build_submission_payload('L1', raw, team='t', seed=1, acquisitions=0)
    raw = _raw_estimates('L1')
    del raw['projector_lens_1']['z_mm']
    with pytest.raises(SubmissionValidationError, match='missing projector_lens_1.z_mm'):
        build_submission_payload('L1', raw, team='t', seed=1, acquisitions=0)


# ---------------------------------------------------------------- schema validation (L1 / L2 / L3)
def _payload(level):
    return build_submission_payload(level, _raw_estimates(level), team='Z2 Probe', seed=50, acquisitions=112)


@pytest.mark.parametrize('level,n', [('L1', 18), ('L2', 33), ('L3', 52)])
def test_validate_exact_coverage(level, n):
    checked = validate_submission_payload(json.loads(json.dumps(_payload(level))), level=level)
    assert sum(len(v) for v in checked['estimates'].values()) == n == EXPECTED_PARAMETER_COUNTS[level]
    assert len(checked['identifiability']) == n
    assert set(checked) == {'team', 'level', 'seed', 'acquisitions', 'images', 'seconds', 'estimates', 'identifiability'}


def _mutations(level):
    el, p = next(iter(HIDDEN_PARAMETERS[level].items()))
    p = p[0]
    key = f'{el}.{p}'

    def set_est(v):
        return lambda d: d['estimates'][el].__setitem__(p, v)
    return {
        'nan_value': set_est([math.nan, 0.1]),
        'inf_sigma': set_est([1.0, math.inf]),
        'zero_sigma': set_est([1.0, 0.0]),
        'negative_sigma': set_est([1.0, -0.1]),
        'bool_value': set_est([True, 0.1]),
        'bare_value': set_est(1.0),
        'triple': set_est([1.0, 0.1, 0.2]),
        'string_value': set_est(['1.0', 0.1]),
        'missing_param': lambda d: d['estimates'][el].pop(p),
        'missing_element': lambda d: d['estimates'].pop(el),
        'extra_param': lambda d: d['estimates'][el].__setitem__('peak_field_T_at_1', [1.0, 0.1]),
        'extra_element': lambda d: d['estimates'].__setitem__('objective_aperture', {'z_mm': [1.0, 0.1]}),
        'invalid_label': lambda d: d['identifiability'].__setitem__(key, 'maybe'),
        'list_label': lambda d: d['identifiability'].__setitem__(key, ['well']),
        'missing_label': lambda d: d['identifiability'].pop(key),
        'extra_label': lambda d: d['identifiability'].__setitem__('foo.bar', 'well'),
        'empty_team': lambda d: d.__setitem__('team', '  '),
        'negative_acq': lambda d: d.__setitem__('acquisitions', -1),
        'bool_acq': lambda d: d.__setitem__('acquisitions', True),
        'float_images': lambda d: d.__setitem__('images', 3.0),
        'invalid_seconds': lambda d: d.__setitem__('seconds', math.nan),
        'inconsistent_label': lambda d: d['identifiability'].__setitem__(key, 'coarse'),
        'over_budget': lambda d: d.__setitem__('acquisitions', 3001),
        'bool_seed': lambda d: d.__setitem__('seed', True),
        'bad_level': lambda d: d.__setitem__('level', 'L4'),
        'list_level': lambda d: d.__setitem__('level', []),
        'dict_level': lambda d: d.__setitem__('level', {}),
        'extra_top': lambda d: d.__setitem__('truth', {}),
        'missing_top': lambda d: d.pop('identifiability'),
    }


@pytest.mark.parametrize('level', ['L1', 'L2', 'L3'])
def test_validate_fail_closed(level):
    for name, mutate in _mutations(level).items():
        payload = json.loads(json.dumps(_payload(level)))
        mutate(payload)
        with pytest.raises(SubmissionValidationError):
            validate_submission_payload(payload)
            pytest.fail(f'mutation {name} was accepted')
    with pytest.raises(SubmissionValidationError, match='differs'):
        validate_submission_payload(_payload('L1'), level='L2')
    with pytest.raises(SubmissionValidationError):
        validate_submission_payload([])


def test_non_string_levels_raise_value_errors_and_keys_are_sanitised():
    for bad in ([], {}, None, 1):
        if bad is not None:                       # level=None means "no expected level"
            with pytest.raises(SubmissionValidationError):
                validate_submission_payload(_payload('L1'), level=bad)
        with pytest.raises(SubmissionValidationError):
            build_submission_payload(bad, {}, team='t', seed=1, acquisitions=0)
        with pytest.raises(AdapterConfigError):
            derive_identifiability({}, bad)
        with pytest.raises(AdapterConfigError):
            open_native_backend('mock', bad, 1)
        with pytest.raises(AdapterConfigError):
            NativeColumnPolicyEnv(SyntheticMockColumn('L1', 1), bad, seed=1)
        with pytest.raises(SeedGuardError):
            guard_seed(bad, 60, allow_practice_seed=True)
    payload = json.loads(json.dumps(_payload('L1')))
    payload['estimates']['/synthetic/user/secret path'] = {}
    payload['identifiability']['x\n/etc/passwd'] = 'well'
    with pytest.raises(SubmissionValidationError) as info:
        validate_submission_payload(payload)
    text = ' '.join(info.value.problems)
    assert '/synthetic' not in text and 'passwd' not in text and '<unknown>' in text


def _with_private_keys(level='L1'):
    payload = json.loads(json.dumps(_payload(level)))
    el = next(iter(HIDDEN_PARAMETERS[level]))
    payload['PRIVATE_TOKEN_123'] = 'x'
    payload['estimates']['PRIVATE_TOKEN_123'] = {'z_mm': [1.0, 0.1]}
    payload['estimates'][el]['PRIVATE_TOKEN_123'] = [1.0, 0.1]
    payload['identifiability']['PRIVATE_TOKEN_123'] = 'well'
    return payload


def test_unknown_keys_are_redacted_even_if_alphanumeric():
    with pytest.raises(SubmissionValidationError) as info:
        validate_submission_payload(_with_private_keys())
    text = ' '.join(info.value.problems) + str(info.value)
    assert 'PRIVATE_TOKEN' not in text and text.count('<unknown>') >= 4
    raw = _raw_estimates('L1')
    raw['PRIVATE_TOKEN_123'] = {}
    raw['diffraction_lens']['PRIVATE_TOKEN_123'] = [1.0, 0.1]
    with pytest.raises(SubmissionValidationError) as info:
        build_submission_payload('L1', raw, team='t', seed=1, acquisitions=0)
    assert 'PRIVATE_TOKEN' not in ' '.join(info.value.problems) and '<unknown>' in ' '.join(info.value.problems)
    # schema names that are merely misplaced are still named (an L3-only parameter on L1)
    payload = json.loads(json.dumps(_payload('L1')))
    payload['estimates']['diffraction_lens']['hysteresis'] = [0.002, 0.001]
    with pytest.raises(SubmissionValidationError, match='diffraction_lens.hysteresis'):
        validate_submission_payload(payload)


def test_cli_verify_only_redacts_unknown_keys(tmp_path, capsys):
    path = tmp_path / 'private.json'
    path.write_text(json.dumps(_with_private_keys()))
    assert _cli().main(['--verify-only', str(path)]) == 1
    captured = capsys.readouterr()
    assert 'PRIVATE_TOKEN' not in captured.out + captured.err and '<unknown>' in captured.err


# ---------------------------------------------------------------- seed guard and backend loader
def test_seed_guard():
    assert classify_seed('L1', 3) == 'denied' and classify_seed('L1', 7) == 'denied'
    assert classify_seed('L1', 12) == 'design_dev' and classify_seed('L2', 125) == 'calibration_dev'
    assert classify_seed('L3', 240) == 'internal_holdback' and classify_seed('L1', 240) == 'L3:internal_holdback'
    assert classify_seed('L1', 1000) == 'protected' and classify_seed('L1', 60) == 'unregistered'
    for bad in (-1, 3, 9, True, 12.0, None):
        with pytest.raises(SeedGuardError):
            guard_seed('L1', bad, allow_practice_seed=True, allow_protected_seed=True)
    for seed in (12, 115, 230, 60):
        with pytest.raises(SeedGuardError, match='allow-practice-seed'):
            guard_seed('L1', seed)
        assert guard_seed('L1', seed, allow_practice_seed=True) == seed
    with pytest.raises(SeedGuardError, match='allow-protected-seed'):
        guard_seed('L1', 1234, allow_practice_seed=True)
    assert guard_seed('L1', 1234, allow_practice_seed=True, allow_protected_seed=True) == 1234


def test_seed_guard_refuses_salt(monkeypatch):
    monkeypatch.setenv('MIC_BENCH_SALT', 'x')
    with pytest.raises(SeedGuardError, match='SALT'):
        guard_seed('L1', 60, allow_practice_seed=True)


class _FakeModules:
    """Stands in for mlm3.column_oracle[.twin|.client]; records constructor calls, opens nothing real."""

    def __init__(self, server_seed=60, client_kw=None, effective_timeout=None, server_level='L2'):
        self.calls = []
        fake = self

        class ColumnOracle(SyntheticMockColumn):
            def __init__(self, level, seed):
                fake.calls.append(('ColumnOracle', level, seed))
                super().__init__(level, seed)

        class ColumnClient(_IdentityColumn):
            def __init__(self, host='127.0.0.1', port=8790, timeout=120.0):
                fake.calls.append(('ColumnClient', host, port, timeout))
                super().__init__(server_level, server_seed, **(client_kw or {}))
                self.timeout = timeout if effective_timeout is None else effective_timeout

        def open_titan(level='L1', seed=3, prefer='edmore', host='127.0.0.1', port=7524):
            fake.calls.append(('open_titan', level, seed, prefer, host, port))
            return SimpleNamespace(col=SyntheticMockColumn(level, seed, flavor='control'))

        self.mods = {
            'mlm3.column_oracle': SimpleNamespace(ColumnOracle=ColumnOracle),
            'mlm3.column_oracle.client': SimpleNamespace(ColumnClient=ColumnClient),
            'mlm3.column_oracle.twin': SimpleNamespace(open_titan=open_titan, ColumnControl=lambda twin: twin.col),
        }

    def __call__(self, name):
        if name not in self.mods:
            raise ImportError(name)
        return self.mods[name]


def _no_modules(name):
    raise ImportError(name)


def test_open_native_backend_with_fake_modules():
    fake = _FakeModules()
    with pytest.raises(SeedGuardError):
        open_native_backend('oracle', 'L1', 12, import_module=fake)
    assert fake.calls == []                                   # refused before anything was constructed
    b = open_native_backend('oracle', 'L1', 12, allow_practice_seed=True, import_module=fake)
    assert b.kind == 'oracle' and fake.calls[-1] == ('ColumnOracle', 'L1', 12)
    b = open_native_backend('option_a', 'L3', 60, allow_practice_seed=True, prefer='harness', import_module=fake)
    assert fake.calls[-1] == ('open_titan', 'L3', 60, 'harness', '127.0.0.1', 7524) and b.col.flavor == 'control'
    b = open_native_backend('client', 'L2', None, url='http://10.0.0.5:9999', timeout_s=600.0,
                            allow_practice_seed=True, import_module=fake)
    assert fake.calls[-1] == ('ColumnClient', '10.0.0.5', 9999, 600.0) and b.seed == 60
    with pytest.raises(SeedGuardError, match='differs'):
        open_native_backend('client', 'L2', 61, allow_practice_seed=True, import_module=fake)
    with pytest.raises(SeedGuardError):
        open_native_backend('client', 'L2', None, import_module=fake)     # server seed still guarded
    with pytest.raises(NativeAdapterError, match='level'):
        open_native_backend('client', 'L1', None, allow_practice_seed=True, import_module=fake)
    with pytest.raises(NativeAdapterError, match='not importable'):
        open_native_backend('oracle', 'L1', 12, allow_practice_seed=True, import_module=_no_modules)
    with pytest.raises(AdapterConfigError):
        open_native_backend('client', 'L2', None, url='ftp://x:1', allow_practice_seed=True, import_module=fake)
    with pytest.raises(AdapterConfigError):
        open_native_backend('client', 'L2', None, url='http://x:notaport', allow_practice_seed=True,
                            import_module=fake)


def test_client_identity_and_timeout_are_enforced():
    # MF-2: info() omits the seed while state() reports a burned one -> never trusted as the requested seed
    fake = _FakeModules(server_seed=3, client_kw=dict(info_drop=('seed',)))
    with pytest.raises(SeedGuardError, match='differs'):
        open_native_backend('client', 'L2', 60, allow_practice_seed=True, import_module=fake)
    with pytest.raises(SeedGuardError, match='denied'):
        open_native_backend('client', 'L2', None, allow_practice_seed=True, import_module=fake)
    fake = _FakeModules(client_kw=dict(info_patch={'seed': 61}))
    with pytest.raises(NativeAdapterError, match='disagree'):
        open_native_backend('client', 'L2', 60, allow_practice_seed=True, import_module=fake)
    # MF-4: no bypass below 300 s, and the effective client timeout is verified
    fake = _FakeModules()
    for bad in (120.0, 299.9, math.nan, math.inf, -1.0):
        with pytest.raises(AdapterConfigError, match='300'):
            open_native_backend('client', 'L2', None, timeout_s=bad, allow_practice_seed=True, import_module=fake)
    with pytest.raises(TypeError):
        open_native_backend('client', 'L2', None, allow_short_timeout=True, import_module=fake)
    fake = _FakeModules(effective_timeout=120.0)
    with pytest.raises(NativeAdapterError, match='300'):
        open_native_backend('client', 'L2', None, timeout_s=600.0, allow_practice_seed=True, import_module=fake)


def test_check_client_timeout():
    assert check_client_timeout(SimpleNamespace(timeout=120.0))
    assert check_client_timeout(SimpleNamespace(timeout=600.0)) == []
    assert check_client_timeout(object())                     # missing timeout is a problem


# ---------------------------------------------------------------- runner and CLI
def test_run_native_policy_with_baseline():
    env = _env(SpyColumn('L3', 'control'), 'L3')
    result = run_native_policy(nominal_prior_baseline, env)
    payload = build_submission_payload('L3', result.estimates, team='t', seed=60, acquisitions=result.acquisitions)
    assert result.acquisitions == 0 and len(payload['identifiability']) == 52
    assert set(payload['identifiability'].values()) == {'not'}                # prior sigma: ratio 1.0
    assert load_policy_entrypoint('mic_agent.column_submission_adapter:nominal_prior_baseline') is nominal_prior_baseline
    for bad in ('nocolon', 'a:b:c', 'mic_agent.column_submission_adapter:DEFAULT_BUDGET'):
        with pytest.raises(AdapterConfigError):
            load_policy_entrypoint(bad)


def _cli():
    spec = importlib.util.spec_from_file_location('submit_column_2_4', REPO / 'scripts' / 'submit_column_2_4.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASELINE = 'mic_agent.column_submission_adapter:nominal_prior_baseline'


def test_cli_mock_run_and_verify_only(tmp_path, capsys):
    cli = _cli()
    out = tmp_path / 'sub' / 'submission.json'
    for level, n in (('L1', 18), ('L2', 33), ('L3', 52)):
        rc = cli.main(['--level', level, '--backend', 'mock', '--seed', '77', '--team', 'Z2 Probe', '--mock-flavor',
                       'control', '--policy', BASELINE, '--calibration-factor', '1.5', '--out', str(out)])
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        assert str(tmp_path) not in captured.out and 'submission.json' in captured.out
        assert 'label_disagreements=0' in captured.out
        data = json.loads(out.read_text())
        assert data['level'] == level and data['seed'] == 77 and data['acquisitions'] == 0
        assert sum(len(v) for v in data['estimates'].values()) == n
        el = next(iter(HIDDEN_PARAMETERS[level]))
        par = HIDDEN_PARAMETERS[level][el][0]
        assert data['estimates'][el][par][1] == pytest.approx(1.5 * prior_scale(par, NOMINAL_GEOMETRY[el]))
        assert cli.main(['--verify-only', str(out), '--level', level]) == 0
        assert 'OK' in capsys.readouterr().out
    assert not list(out.parent.glob('.*.tmp'))
    bad = json.loads(out.read_text())
    bad['estimates']['c1_lens']['gain'][1] = -1.0
    bad_path = tmp_path / 'bad.json'
    bad_path.write_text(json.dumps(bad))
    assert cli.main(['--verify-only', str(bad_path)]) == 1
    assert 'sigma must be > 0' in capsys.readouterr().err
    bad['level'] = []
    bad_path.write_text(json.dumps(bad))
    assert cli.main(['--verify-only', str(bad_path)]) == 1
    assert 'level must be' in capsys.readouterr().err
    # the L1-only default policy module is refused on L2 before any backend opens
    assert cli.main(['--level', 'L2', '--backend', 'mock', '--seed', '1', '--team', 't', '--out',
                     str(tmp_path / 'x.json')]) == 2
    assert 'L1 only' in capsys.readouterr().err
    # a real backend without the explicit seed flag is refused, no file written
    assert cli.main(['--level', 'L1', '--backend', 'oracle', '--seed', '12', '--team', 't', '--policy', BASELINE,
                     '--out', str(tmp_path / 'y.json')]) == 2
    assert 'allow-practice-seed' in capsys.readouterr().err and not (tmp_path / 'y.json').exists()
    # removed bypass flag
    with pytest.raises(SystemExit):
        cli.main(['--level', 'L1', '--backend', 'client', '--team', 't', '--allow-short-timeout', '--out', 'x'])
    capsys.readouterr()


def test_cli_refuses_blank_team_and_bad_c_cal_before_opening(tmp_path, capsys, monkeypatch):
    cli = _cli()

    def never(*a, **k):
        raise AssertionError('backend must not be opened')
    monkeypatch.setattr(cli, 'open_native_backend', never)
    monkeypatch.setattr(cli, 'load_policy_entrypoint', never)
    for extra in (['--team', '   '], ['--team', 't', '--calibration-factor', 'nan'],
                  ['--team', 't', '--calibration-factor', 'inf'], ['--team', 't', '--calibration-factor', '0.5']):
        rc = cli.main(['--level', 'L1', '--backend', 'mock', '--seed', '1', '--policy', BASELINE,
                       '--out', str(tmp_path / 'z.json'), *extra])
        assert rc == 2 and 'refused' in capsys.readouterr().err
    assert not (tmp_path / 'z.json').exists()


def test_cli_prints_only_safe_diagnostics(tmp_path, capsys, monkeypatch):
    cli = _cli()

    def leaky_policy(env):
        raise ValueError('/synthetic/someone/secret.env token=abc')
    monkeypatch.setattr(cli, 'load_policy_entrypoint', lambda spec: leaky_policy)
    rc = cli.main(['--level', 'L1', '--backend', 'mock', '--seed', '1', '--team', 't', '--policy', BASELINE,
                   '--out', str(tmp_path / 'w.json')])
    err = capsys.readouterr().err
    assert rc == 3 and err.strip() == 'run failed: ValueError'
    assert not (tmp_path / 'w.json').exists()


@pytest.mark.parametrize('exposure,binning,expected', [
    (0.01, 8, 1 / math.sqrt(8)), (5.0, 4, 0.5), (10.0, 1, 2.0), (15.0, 16, 0.75),
    (9.9999999999, 4, 1.0),
])
def test_full_acquisition_cost(exposure, binning, expected):
    assert cost(exposure, binning) == pytest.approx(expected)


class _FractionalColumn(SyntheticMockColumn):
    def __init__(self, level='L1', seed=60):
        super().__init__(level, seed, flavor='client')
        self.spent = 0.0
        self.remaining_s = 5400.0

    def time_left(self):
        return self.remaining_s

    def _info(self):
        return dict(super()._info(), budget=2.25, budget_used=round(self.spent, 6))

    def state(self):
        return dict(super().state(), budget_used=round(self.spent, 6))

    def acquire(self, exposure_s=0.01, binning=8):
        frame = super().acquire(exposure_s, binning)
        charge = cost(exposure_s, binning)
        self.spent += charge
        return dict(frame, acquisitions=self.acquisitions, budget_used=round(self.spent, 6), cost=charge)


def test_fractional_budget_and_six_decimal_reconciliation():
    col = _FractionalColumn()
    env = NativeColumnPolicyEnv(col, 'L1', seed=60)
    assert env.max_acquisitions == 2.25
    for _ in range(4):
        assert env.act('acquire')['ok']
    for _ in range(3):
        assert env.act('acquire', exposure_s=5, binning=16)['ok']
    assert not env.act('acquire', binning=16)['ok']
    assert env.reconcile() == col.acquisitions == 7
    assert env.budget_used == pytest.approx(math.sqrt(2) + 0.75)
    col.spent -= 0.2
    with pytest.raises(NativeAdapterError):
        env.reconcile()
    assert env.void


@pytest.mark.parametrize('bad', [True, '0', math.nan, math.inf, -1])
@pytest.mark.parametrize('field', ['budget', 'budget_used', 'cost'])
def test_invalid_accounting_every_channel(field, bad):
    for source in ('state_patch', 'info_patch'):
        with pytest.raises(NativeAdapterError):
            read_backend_identity(_IdentityColumn('L1', 1, **{source: {field: bad}}))
    env = _env(_Frame(lambda shot: shot.update({field: bad})), 'L1')
    with pytest.raises(NativeAdapterError) as error:
        env.act('acquire')
    assert env.void and error.value.__context__ is error.value.__cause__ is None


@pytest.mark.parametrize('field,value', [('cost', 0), ('cost', 0.5), ('budget_used', 0),
                                         ('acquisitions', True), ('budget', 0)])
def test_inconsistent_frame_charges_void(field, value):
    env = _env(_Frame(lambda shot: shot.update({field: value})), 'L1')
    with pytest.raises(NativeAdapterError):
        env.act('acquire')
    assert env.void


def test_absent_info_distinct_from_explicit_none():
    col = SyntheticMockColumn('L1', 60)
    assert read_backend_identity(col)['budget'] == 3000.0
    for value in (None, {}, False):
        col.info = value
        with pytest.raises(NativeAdapterError):
            read_backend_identity(col)
    col.info = lambda: {'budget': None}
    assert read_backend_identity(col)['budget'] == 3000.0


@pytest.fixture
def solver(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    spec = importlib.util.spec_from_file_location('solve', REPO / 'solve.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fake = _FakeModules(server_seed=1234)
    module.calls = fake.calls

    def fake_open(*args, **kwargs):
        return open_native_backend(*args, **kwargs, import_module=fake)

    monkeypatch.setattr(adapter, 'open_native_backend', fake_open)
    return module


@pytest.mark.parametrize('extra, arm, factor', [
    ([], 'l2_rk4_static_fisher', 2.9134793674407256),
    (['--arm', 'l2_rk4_fixed_sweep'], 'l2_rk4_fixed_sweep', 3.2301458555331077),
    (['--arm', 'nominal_design'], 'nominal_design', 1.0),
])
def test_organiser_command_secret_seed_mock(solver, tmp_path, monkeypatch, extra, arm, factor):
    out = tmp_path / 'L2_1234.json'
    real_replace = solver.os.replace
    writes = []

    def record(src, dst):
        assert Path(src).parent == out.parent and Path(dst) == out
        writes.append(validate_submission_payload(json.loads(Path(src).read_text())))
        real_replace(src, dst)

    run = adapter.run_native_policy

    def mock_run(policy, env):
        assert policy is load_policy_entrypoint(f'mic_agent.policies.column_l2_rk4:{arm}')
        return run(lambda facade: _raw_estimates('L2', ratio=0.08), env)

    monkeypatch.setattr(adapter, 'run_native_policy', mock_run)
    monkeypatch.setattr(solver.os, 'replace', record)
    assert solver.main(['--level', 'L2', '--seed', '1234', '--url', 'http://127.0.0.1:8790',
                        '--out', str(out), '--team', 'name', *extra]) == 0
    assert solver.calls == [('ColumnClient', '127.0.0.1', 8790, 600.0)]
    assert len(writes) == 2
    for data in writes:
        assert data['team'] == 'name' and data['seed'] == 1234 and data['level'] == 'L2'
        assert data['images'] == data['acquisitions'] == 0 and isinstance(data['acquisitions'], float)
    assert writes[0]['estimates'] == solver._nominal('L2')
    assert set(writes[0]['identifiability'].values()) == {'not'}
    assert writes[1]['estimates']['c3_lens']['z_mm'][1] == pytest.approx(0.16 * factor)
    assert writes[1]['identifiability'] == derive_identifiability(writes[1]['estimates'], 'L2')
    assert not list(tmp_path.glob('.*.tmp'))


def test_local_default_arm_and_atomic_update(solver, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / 'L1_60.json'
    loaded = []

    def policy(facade):
        assert isinstance(facade, PolicyFacade)
        startup = json.loads(out.read_text())
        assert set(startup['identifiability'].values()) == {'not'}
        assert facade.act('acquire')['ok']
        assert not facade.act('acquire')['ok']
        return _raw_estimates('L1', 0.08)

    monkeypatch.setattr(adapter, 'load_policy_entrypoint', lambda spec: loaded.append(spec) or policy)
    assert solver.main(['--level', 'L1', '--seed', '60', '--local', '--budget', '0.4',
                        '--time-limit', '5400']) == 0
    assert loaded == ['mic_agent.policies.column_inversion:gauss_newton_static_fisher_order']
    assert callable(load_policy_entrypoint(loaded[0]))
    assert solver.calls == [('ColumnOracle', 'L1', 60)]
    data = validate_submission_payload(json.loads(out.read_text()))
    assert data['acquisitions'] == 0.354 and data['images'] == 1
    assert data['estimates']['diffraction_lens']['z_mm'][1] == pytest.approx(0.16 * 3.3190313754546352)
    assert set(data['identifiability'].values()) == {'coarse'}
    assert data['identifiability'] == derive_identifiability(data['estimates'], 'L1')


@pytest.mark.parametrize('arm, expected', [
    (None, 3.3190313754546352),
    ('gauss_newton_fixed_sweep', 3.043584312930332),
    ('gauss_newton_active_a_optimal', 23.835915690503903),
    ('nominal_design', 1.0),
])
def test_locked_l1_arm_factors(solver, arm, expected):
    args = solver.parse_args(['--level', 'L1', '--seed', '60'] + (['--arm', arm] if arm else []))
    assert solver._calibration(args) == expected


@pytest.mark.parametrize('content', [None, '{', '{"calibration_c":{"L2":1}}'])
@pytest.mark.parametrize('explicit', [False, True])
def test_invalid_l1_manifest_never_connects(solver, tmp_path, monkeypatch, content, explicit, capsys):
    path = tmp_path / 'invalid.json'
    if content is not None:
        path.write_text(content)
    args = ['--level', 'L1', '--seed', '60', '--out', str(tmp_path / 'prior.json')]
    if explicit:
        args.extend(['--calibration-file', str(path)])
    else:
        monkeypatch.setattr(solver, 'CALIBRATION_FILE', path)
    assert solver.main(args) == 2
    assert 'calibration' in capsys.readouterr().err
    assert not solver.calls
    prior = validate_submission_payload(json.loads((tmp_path / 'prior.json').read_text()))
    assert prior['estimates'] == solver._nominal('L1')


def test_calibration_import_error_keeps_startup_prior(solver, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'prior.json'
    # L1 imports this name in _calibration, after the initial adapter import.
    monkeypatch.delattr(adapter, 'nominal_prior_baseline')
    assert solver.main(['--level', 'L1', '--seed', '60', '--out', str(out)]) == 2
    assert not solver.calls
    assert capsys.readouterr().err == 'Missing or invalid locked calibration for L1.\n'
    assert validate_submission_payload(json.loads(out.read_text()))['estimates'] == solver._nominal('L1')


def test_timeout_before_environment_keeps_startup_prior(solver, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'prior.json'

    def timeout(*args):
        raise TimeoutError(str(tmp_path))

    monkeypatch.setattr(solver, '_open', timeout)
    assert solver.main(['--level', 'L1', '--seed', '60', '--out', str(out)]) == 1
    assert capsys.readouterr().err == 'Run stopped. Nominal submission retained.\n'
    prior = validate_submission_payload(json.loads(out.read_text()))
    assert prior['estimates'] == solver._nominal('L1') and prior['images'] == 0


def test_uncaught_margin_timeout_preserves_spend(solver, tmp_path, monkeypatch, capsys):
    out = tmp_path / 'prior.json'
    col = _FractionalColumn()
    monkeypatch.setattr(adapter, 'open_native_backend', lambda *a, **kw: SimpleNamespace(col=col))

    def fit(facade):
        assert facade.act('acquire', binning=4)['ok']
        col.remaining_s = solver.MARGIN_S
        facade.act('acquire')
        pytest.fail('second acquisition should time out')

    monkeypatch.setattr(solver, '_policy', lambda args: fit)
    assert solver.main(['--level', 'L1', '--seed', '60', '--out', str(out)]) == 0
    assert capsys.readouterr().err == 'Time margin reached. Nominal submission retained.\n'
    prior = validate_submission_payload(json.loads(out.read_text()))
    assert prior['estimates'] == solver._nominal('L1')
    assert prior['images'] == 1 and prior['acquisitions'] == 0.5


@pytest.mark.parametrize('failure', [TimeoutError, RuntimeError])
def test_solver_failure_leaves_valid_prior(solver, tmp_path, monkeypatch, capsys, failure):
    out = tmp_path / 'fallback.json'
    seen = []

    def broken(facade):
        seen.append(json.loads(out.read_text()))
        facade.act('acquire', binning=4)
        raise failure('PRIVATE_CANARY')

    monkeypatch.setattr(adapter, 'load_policy_entrypoint', lambda spec: broken)
    lock = tmp_path / 'plugin.json'
    lock.write_text(json.dumps({'calibration_c': {'L3': 2.0}}))
    monkeypatch.setattr(solver, 'CALIBRATION_FILE', lock)
    assert solver.main(['--level', 'L3', '--seed', '60', '--local', '--policy', 'plugin:fit',
                        '--out', str(out)]) == 1
    assert 'PRIVATE_CANARY' not in capsys.readouterr().err
    data = validate_submission_payload(json.loads(out.read_text()))
    assert data['estimates'] == seen[0]['estimates']
    assert data['estimates']['c1_lens']['hysteresis'] == [0.0, 0.002]
    assert data['images'] == 1 and data['acquisitions'] == 0.5


def test_time_left_guard(solver, tmp_path, monkeypatch):
    col = _FractionalColumn()
    col.remaining_s = 119.0
    monkeypatch.setattr(adapter, 'open_native_backend', lambda *a, **kw: SimpleNamespace(col=col))
    monkeypatch.setattr(solver, '_policy', lambda args: pytest.fail('solver should not start'))
    out = tmp_path / 'guard.json'
    assert solver.main(['--level', 'L1', '--seed', '60', '--out', str(out)]) == 0
    assert validate_submission_payload(json.loads(out.read_text()))['images'] == 0
    col.remaining_s = 130
    env = NativeColumnPolicyEnv(col, 'L1', seed=60)
    assert env.act('acquire')['ok']
    col.remaining_s = 100
    with pytest.raises(TimeoutError, match='margin'):
        env.act('acquire')
    assert col.acquisitions == 1 and not env.void


@pytest.mark.parametrize('url', ['ftp://host:99', 'http://host:0', 'http://a:bad', 'http://user:secret@host',
                                 'http://[', 'http://host?secret', 'http://a b', 'host:89'])
def test_invalid_url_never_connects(solver, url, tmp_path, capsys):
    assert solver.main(['--level', 'L2', '--seed', '1234', '--url', url, '--out', str(tmp_path / 'x')]) == 2
    assert not solver.calls and url not in capsys.readouterr().err
    prior = validate_submission_payload(json.loads((tmp_path / 'x').read_text()))
    assert prior['estimates'] == solver._nominal('L2')


def test_default_l1_real_policy_on_mock_only(solver, tmp_path, monkeypatch):
    from mic_agent.policies.column_inversion import ColumnForwardModel

    # No block fits this budget. Keep the actual policy, fit and output path,
    # but stub the unused ray-model setup (including its JIT compilation).
    monkeypatch.setattr(ColumnForwardModel, '_solve_nominal_design',
                        lambda self: (0., np.zeros_like(self.lz_all), None, None))
    monkeypatch.setattr(ColumnForwardModel, '_build_upstream_quadratures', lambda self: {})
    out = tmp_path / 'l1.json'
    args = ['--level', 'L1', '--seed', '60', '--local', '--budget', '0.5', '--out', str(out)]
    for extra in ([], ['--arm', 'nominal_design'], ['--policy', BASELINE]):
        assert solver.main(args + extra) == 0
        assert validate_submission_payload(json.loads(out.read_text()))['images'] == 0


def test_server_info_deadline_and_clock_failure():
    col = _IdentityColumn('L1', 60, info_patch={'time_limit_s': 5400.0, 'elapsed_s': 5300.0})
    env = _env(col, 'L1')
    assert env.time_left() <= 100
    with pytest.raises(TimeoutError):
        env.act('acquire')
    assert not env.void and env.time_exhausted and not col.acquisitions

    def broken_clock():
        raise ValueError('PRIVATE_CANARY')

    col.time_left = broken_clock
    env = _env(col, 'L1')
    with pytest.raises(NativeAdapterError) as error:
        env.act('acquire')
    assert env.void and error.value.__context__ is error.value.__cause__ is None
    assert 'PRIVATE_CANARY' not in str(error.value)


def test_https_client_does_not_downgrade():
    fake = _FakeModules()
    constructor = fake.mods['mlm3.column_oracle.client'].ColumnClient

    class TLSClient(constructor):
        def __init__(self, host, port, timeout):
            super().__init__(host, port, timeout)
            self.url = f'http://{host}:{port}/call'

        def state(self):
            assert self.url == 'https://example.org:9443/call'
            return super().state()

    fake.mods['mlm3.column_oracle.client'].ColumnClient = TLSClient
    backend = open_native_backend('client', 'L2', 60, url='https://example.org:9443/path',
                                  import_module=fake, allow_practice_seed=True)
    assert backend.col.url == 'https://example.org:9443/call'


def test_package_discovery_without_edmore(solver, tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    launch = tmp_path / 'launch'
    vendor = launch / 'vendor' / 'talos-twin'
    (checkout / 'mlm3' / 'column_oracle').mkdir(parents=True)
    (vendor / 'tem_twin3').mkdir(parents=True)
    (launch / 'nested').mkdir()
    monkeypatch.chdir(launch / 'nested')
    monkeypatch.setattr(solver, '__file__', str(checkout / 'entry' / 'solve.py'))
    monkeypatch.delenv('EDMORE', raising=False)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    solver._find_packages()
    solver._find_packages()
    assert sys.path.count(str(checkout)) == sys.path.count(str(vendor)) == 1


@pytest.mark.parametrize('attempt_more', [False, True])
def test_finished_and_partial_solve_inside_margin(solver, tmp_path, monkeypatch, attempt_more):
    col = _FractionalColumn()
    monkeypatch.setattr(adapter, 'open_native_backend', lambda *a, **kw: SimpleNamespace(col=col))

    def fit(facade):
        assert facade.act('acquire')['ok']
        col.remaining_s = 90.0
        assert facade.time_left_s() == 90.0
        estimates = _raw_estimates('L1')
        if attempt_more:
            with pytest.raises(TimeoutError):
                facade.act('acquire')
            del estimates['diffraction_lens']['gain']
        return estimates

    monkeypatch.setattr(solver, '_policy', lambda args: fit)
    out = tmp_path / 'partial.json'
    assert solver.main(['--level', 'L1', '--seed', '60', '--out', str(out)]) == 0
    data = validate_submission_payload(json.loads(out.read_text()))
    assert data['images'] == col.acquisitions == 1
    assert list(data['identifiability'].values()).count('coarse') == 18 - int(attempt_more)


@pytest.mark.parametrize('digits', [3, 4, 6])
def test_adopt_rounded_cost_and_cumulative_spend(digits):
    class Rounded(_FractionalColumn):
        def acquire(self, exposure_s, binning):
            shot = super().acquire(exposure_s, binning)
            shot['cost'] = round(shot['cost'], digits)
            self.spent = self.acquisitions * shot['cost']
            return dict(shot, budget_used=self.spent)

        def _info(self):
            return dict(super()._info(), budget_used=round(self.spent, 3))

    col = Rounded()
    env = NativeColumnPolicyEnv(col, 'L1', seed=60)
    for _ in range(4):
        assert env.act('acquire')['ok']
    assert env.reconcile() == 4
    assert env.budget_used == col.state()['budget_used']
    assert len(env.warnings) == 2


@pytest.mark.parametrize('clock', [None, math.inf])
def test_optional_clock_uses_local_deadline(clock):
    col = _IdentityColumn('L1', 60, info_patch={'time_limit_s': 30, 'elapsed_s': None})
    col.time_left = lambda: clock
    env = _env(col, 'L1', deadline=time.monotonic() + 500)
    assert 490 < env.time_left() <= 500
    assert env.act('acquire')['ok']


@pytest.mark.parametrize('level', ['L1', 'L2', 'L3'])
def test_initial_prior_without_site_packages(level, tmp_path):
    out = tmp_path / 'fallback.json'
    proc = subprocess.run([sys.executable, '-I', '-S', str(REPO / 'solve.py'), '--level', level,
                           '--seed', '60', '--out', str(out), '--time-limit', '1'], capture_output=True)
    assert proc.returncode == 1 and b'Could not import column adapter' in proc.stderr
    data = validate_submission_payload(json.loads(out.read_text()))
    assert out.stat().st_mode & 0o777 == 0o644
    assert data['estimates'] == {el: {p: [NOMINAL_GEOMETRY[el].get(p, 0.), prior_scale(p, NOMINAL_GEOMETRY[el])]
                                     for p in ps} for el, ps in HIDDEN_PARAMETERS[level].items()}


@pytest.mark.parametrize('bad', [[math.nan, 0.01], [1., math.inf], [1., 0.], [1., -1.]])
def test_locked_calibration_and_repair_on_official_command(solver, monkeypatch, tmp_path, capsys, bad):
    path = tmp_path / 'calibration_locked.json'
    monkeypatch.setattr(solver, 'CALIBRATION_FILE', path)
    path.write_text(json.dumps({'L1': 1, 'L2': 2, 'L3': 3}))
    estimates = _raw_estimates('L2', ratio=0.08)
    estimates['c3_lens']['gain'] = bad
    monkeypatch.setattr(solver, '_policy', lambda args: lambda facade: estimates)
    out = tmp_path / 'locked.json'
    assert solver.main(['--level', 'L2', '--seed', '1234', '--url', 'http://column_server:9000/proxy',
                        '--team', 'team', '--out', str(out)]) == 0
    assert solver.calls == [('ColumnClient', 'column_server', 9000, 600.0)]
    assert out.stat().st_mode & 0o777 == 0o644
    data = validate_submission_payload(json.loads(out.read_text()))
    assert data['estimates']['c3_lens']['gain'] == [1., 0.05]
    assert data['identifiability']['c3_lens.gain'] == 'not'
    assert list(data['identifiability'].values()).count('coarse') == 32
    assert data['estimates']['c3_lens']['z_mm'][1] == pytest.approx(0.32)
    assert 'Repaired parameters: 1' in capsys.readouterr().err


def test_native_exposure_limit():
    col = _FractionalColumn()
    env = NativeColumnPolicyEnv(col, 'L1', seed=60)
    assert env.first_observation['summary']['ranges']['exposure_s'][1] == 5.
    assert not env.act('acquire', exposure_s=5.001)['ok']
    assert env.act('acquire', exposure_s=5.)['ok']
    assert col.acquisitions == 1


@pytest.mark.parametrize('failures,expected', [(2, 0), (100, 1)])
def test_startup_retry_only_on_refusal(solver, tmp_path, monkeypatch, failures, expected):
    fake = _FakeModules(server_seed=1234)
    client = fake.mods['mlm3.column_oracle.client'].ColumnClient
    attempts = []
    sleeps = []

    class Starting(client):
        def state(self):
            attempts.append(1)
            if len(attempts) <= failures:
                raise URLError(ConnectionRefusedError('PRIVATE_CANARY'))
            return super().state()

    fake.mods['mlm3.column_oracle.client'].ColumnClient = Starting
    monkeypatch.setattr(adapter, 'open_native_backend',
                        lambda *a, **kw: open_native_backend(*a, **kw, import_module=fake))
    monkeypatch.setattr(solver, 'time', SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append))
    out = tmp_path / 'startup.json'
    assert solver.main(['--level', 'L2', '--seed', '1234', '--out', str(out), '--policy', BASELINE]) == expected
    assert 0 < sum(sleeps) <= 15
    assert len(fake.calls) == len(sleeps) + 1
    assert validate_submission_payload(json.loads(out.read_text()))['images'] == 0


@pytest.mark.parametrize('table', [{'L2': True}, {'L2': 0.9}, {'L1': 2}, {'L2': math.inf}])
def test_bad_calibration_never_connects(solver, tmp_path, table):
    path = tmp_path / 'custom.json'
    path.write_text(json.dumps(table))
    out = tmp_path / 'prior.json'
    assert solver.main(['--level', 'L2', '--seed', '1234', '--calibration-file', str(path),
                        '--out', str(out)]) == 2
    assert not solver.calls
    assert set(validate_submission_payload(json.loads(out.read_text()))['identifiability'].values()) == {'not'}


def test_identity_mismatch_is_not_retried(solver, tmp_path, monkeypatch):
    monkeypatch.setattr(solver.time, 'sleep', lambda delay: pytest.fail('unexpected retry'))
    assert solver.main(['--level', 'L2', '--seed', '1235', '--out', str(tmp_path / 'prior.json')]) == 1
    assert len(solver.calls) == 1


def test_locked_l2_receipt(solver):
    raw = (REPO / 'bench/results/2026-12-16-column-2-4-l2-calibration/calibration_c_receipt.json').read_bytes()
    receipt = json.loads(raw)
    lock = json.loads(solver.CALIBRATION_FILE.read_text())
    provenance = lock['l2_provenance']
    assert provenance['receipt_sha256'] == hashlib.sha256(raw).hexdigest()
    assert provenance['frozen_commit'] == receipt['commit']
    assert provenance['policy_sha256'] == receipt['policy_sha256']
    assert provenance['max_acquisitions'] == receipt['max_acquisitions'] == 140
    assert lock['calibration_c_by_arm_L2'] == receipt['calibration_c_by_arm']
    arm = lock['default_arms']['L2']
    assert arm == solver.DEFAULT_ARM_L2 == 'l2_rk4_static_fisher'
    assert lock['calibration_c']['L2'] == receipt['calibration_c_by_arm'][arm] == 2.9134793674407256


def test_locked_l3_receipt(solver):
    raw = (REPO / 'bench/results/2026-12-17-column-2-4-l3-calibration/calibration_c_receipt.json').read_bytes()
    receipt = json.loads(raw)
    lock = json.loads(solver.CALIBRATION_FILE.read_text())
    provenance = lock['l3_provenance']
    assert provenance['receipt_sha256'] == hashlib.sha256(raw).hexdigest()
    assert provenance['frozen_commit'] == '9453eb0e3f716afcd4e890dc95b48675850f2122' == receipt['commit']
    assert provenance['policy_sha256'] == receipt['policy_sha256']
    assert provenance['max_acquisitions'] == receipt['max_acquisitions'] == 150
    assert provenance['selected_arm'] == 'l3_rk4_fixed_sweep'
    assert provenance['fallback_triggered_on_calibration'] is True
    assert lock['uncalibrated_nominal_only_levels'] == []
    assert lock['calibration_c_by_arm_L3'] == receipt['calibration_c_by_arm']
    arm = lock['default_arms']['L3']
    assert arm == solver.DEFAULT_ARM_L3 == 'l3_rk4_fixed_sweep'
    assert lock['calibration_c']['L3'] == receipt['calibration_c_by_arm'][arm] == 1.0067391996880706


@pytest.mark.parametrize('extra, arm, factor', [
    ([], 'l3_rk4_fixed_sweep', 1.0067391996880706),
    (['--arm', 'l3_rk4_static_fisher'], 'l3_rk4_static_fisher', 1.5885718170529144),
    (['--arm', 'nominal_design'], 'nominal_design', 1.1024985862266028),
])
def test_organiser_command_l3_secret_seed_mock(solver, tmp_path, monkeypatch, extra, arm, factor):
    out = tmp_path / 'L3_1234.json'
    real_replace = solver.os.replace
    writes = []
    fake_l3 = _FakeModules(server_seed=1234, server_level='L3')

    def record(src, dst):
        assert Path(src).parent == out.parent and Path(dst) == out
        writes.append(validate_submission_payload(json.loads(Path(src).read_text())))
        real_replace(src, dst)

    run = adapter.run_native_policy

    def mock_run(policy, env):
        assert policy is load_policy_entrypoint(f'mic_agent.policies.column_l3:{arm}')
        return run(lambda facade: _raw_estimates('L3', ratio=0.08), env)

    monkeypatch.setattr(
        adapter, 'open_native_backend',
        lambda *args, **kwargs: open_native_backend(*args, **kwargs, import_module=fake_l3),
    )
    monkeypatch.setattr(adapter, 'run_native_policy', mock_run)
    monkeypatch.setattr(solver.os, 'replace', record)
    assert solver.main(['--level', 'L3', '--seed', '1234', '--url', 'http://127.0.0.1:8790',
                        '--out', str(out), '--team', 'name', *extra]) == 0
    assert fake_l3.calls == [('ColumnClient', '127.0.0.1', 8790, 600.0)]
    assert len(writes) == 2
    for data in writes:
        assert data['team'] == 'name' and data['seed'] == 1234 and data['level'] == 'L3'
        assert data['images'] == data['acquisitions'] == 0 and isinstance(data['acquisitions'], float)
    assert writes[0]['estimates'] == solver._nominal('L3')
    assert set(writes[0]['identifiability'].values()) == {'not'}
    assert writes[1]['estimates']['c1_lens']['z_mm'][1] == pytest.approx(0.16 * factor)
    assert writes[1]['identifiability'] == derive_identifiability(writes[1]['estimates'], 'L3')
    assert not list(tmp_path.glob('.*.tmp'))


@pytest.mark.parametrize('level, extra', [
    ('L2', ['--arm', 'bogus']),
    ('L2', ['--calibration-factor', '1']),
    ('L2', ['--arm', 'l2_rk4_fixed_sweep', '--calibration-factor', '2.9134793674407256']),
    ('L3', ['--arm', 'bogus']),
    ('L3', ['--calibration-factor', '1']),
    ('L3', ['--arm', 'l3_rk4_static_fisher', '--calibration-factor', '1.0067391996880706']),
])
def test_invalid_arm_or_factor_never_connects(solver, level, extra, tmp_path):
    assert solver.main(['--level', level, '--seed', '1234', '--out', str(tmp_path / 'prior.json'), *extra]) == 2
    assert not solver.calls


@pytest.mark.parametrize('extra', [[], ['--policy', BASELINE]])
def test_missing_l2_lock_rejects_old_nominal_fallback(solver, tmp_path, extra):
    path = tmp_path / 'custom.json'
    path.write_text(json.dumps({'calibration_c': {'L1': 2}, 'uncalibrated_nominal_only_levels': ['L2', 'L3']}))
    assert solver.main(['--level', 'L2', '--seed', '1234', '--calibration-file', str(path),
                        '--out', str(tmp_path / 'prior.json'), *extra]) == 2
    assert not solver.calls


def test_nominal_only_l3_is_unscaled(solver, tmp_path, monkeypatch, capsys):
    lock = json.loads(solver.CALIBRATION_FILE.read_text())
    assert lock['calibration_c'] == {
        'L1': 3.3190313754546352,
        'L2': 2.9134793674407256,
        'L3': 1.0067391996880706,
    }
    assert lock['uncalibrated_nominal_only_levels'] == []

    uncal_path = tmp_path / 'l3_nominal_only.json'
    uncal_path.write_text(json.dumps({
        'calibration_c': {'L1': 3.3190313754546352, 'L2': 2.9134793674407256},
        'uncalibrated_nominal_only_levels': ['L3'],
    }))
    monkeypatch.setattr(solver, 'CALIBRATION_FILE', uncal_path)
    out = tmp_path / 'prior.json'
    # With uncalibrated L3 lock file, installed L3 solver plugin fails closed.
    assert solver.main(['--level', 'L3', '--local', '--seed', '1234', '--out', str(out),
                        '--calibration-factor', '1']) == 2
    assert not solver.calls and 'calibration' in capsys.readouterr().err

    def missing_l3(spec):
        if spec == 'mic_agent.policies.column_l3:l3_rk4_fixed_sweep':
            raise ModuleNotFoundError('No module named column_l3', name='mic_agent.policies.column_l3')
        pytest.fail(f'unexpected spec {spec!r}')

    monkeypatch.setattr(adapter, 'load_policy_entrypoint', missing_l3)
    assert solver.main(['--level', 'L3', '--local', '--seed', '1234', '--out', str(out),
                        '--calibration-factor', '1']) == 0
    assert validate_submission_payload(json.loads(out.read_text()))['estimates'] == solver._nominal('L3')


@pytest.mark.parametrize('extra', [[], ['--policy', 'plugin:fit'], ['--calibration-factor', '1']])
def test_unlocked_l3_solver_never_connects(solver, extra, tmp_path, monkeypatch, capsys):
    uncal_path = tmp_path / 'l3_nominal_only.json'
    uncal_path.write_text(json.dumps({
        'calibration_c': {'L1': 3.3190313754546352, 'L2': 2.9134793674407256},
        'uncalibrated_nominal_only_levels': ['L3'],
    }))
    monkeypatch.setattr(solver, 'CALIBRATION_FILE', uncal_path)

    def load(spec):
        assert spec == ('plugin:fit' if '--policy' in extra else 'mic_agent.policies.column_l3:l3_rk4_fixed_sweep')
        return lambda facade: pytest.fail('unlocked solver ran')

    monkeypatch.setattr(adapter, 'load_policy_entrypoint', load)
    out = tmp_path / 'prior.json'
    assert solver.main(['--level', 'L3', '--seed', '1234', '--out', str(out), *extra]) == 2
    assert not solver.calls and 'calibration' in capsys.readouterr().err
    assert validate_submission_payload(json.loads(out.read_text()))['estimates'] == solver._nominal('L3')


def test_l1_factor_cannot_bypass_lock(solver, tmp_path, monkeypatch):
    args = ['--level', 'L1', '--seed', '1234', '--out', str(tmp_path / 'prior.json')]
    assert solver.main(args + ['--calibration-factor', '1']) == 2
    monkeypatch.setattr(solver, 'CALIBRATION_FILE', tmp_path / 'missing.json')
    assert solver.main(args + ['--calibration-factor', '3.3190313754546352']) == 2
    assert not solver.calls


def test_shipped_lock_policy_l3_solve_alias_binds_static_fisher_c(solver, tmp_path, monkeypatch):
    fake_l3 = _FakeModules(server_seed=1234, server_level='L3')
    monkeypatch.setattr(
        adapter, 'open_native_backend',
        lambda *args, **kwargs: open_native_backend(*args, **kwargs, import_module=fake_l3),
    )
    run = adapter.run_native_policy
    expected_c = 1.5885718170529144
    wrong_fixed_c = 1.0067391996880706

    def mock_run(policy, env):
        assert policy is load_policy_entrypoint('mic_agent.policies.column_l3:solve')
        return run(lambda facade: _raw_estimates('L3', ratio=0.08), env)

    monkeypatch.setattr(adapter, 'run_native_policy', mock_run)
    out = tmp_path / 'l3_solve.json'
    assert solver.main(['--level', 'L3', '--seed', '1234', '--url', 'http://127.0.0.1:8790',
                        '--policy', 'mic_agent.policies.column_l3:solve',
                        '--out', str(out), '--team', 'name']) == 0
    payload = validate_submission_payload(json.loads(out.read_text()))
    assert payload['estimates']['c1_lens']['z_mm'][1] == pytest.approx(0.16 * expected_c)
    assert solver.main(['--level', 'L3', '--seed', '1234', '--url', 'http://127.0.0.1:8790',
                        '--policy', 'mic_agent.policies.column_l3:solve',
                        '--calibration-factor', str(expected_c),
                        '--out', str(out), '--team', 'name']) == 0
    pre_calls = len(fake_l3.calls)
    assert solver.main(['--level', 'L3', '--seed', '1234', '--url', 'http://127.0.0.1:8790',
                        '--policy', 'mic_agent.policies.column_l3:solve',
                        '--calibration-factor', str(wrong_fixed_c),
                        '--out', str(tmp_path / 'reject.json'), '--team', 'name']) == 2
    assert len(fake_l3.calls) == pre_calls

    # Arm-specific calibration binding also holds for explicit L1/L2 --policy specs.
    assert solver.main(['--level', 'L1', '--seed', '60',
                        '--policy', 'mic_agent.policies.column_inversion:gauss_newton_fixed_sweep',
                        '--calibration-factor', '3.3190313754546352',
                        '--out', str(tmp_path / 'l1_reject.json')]) == 2
    assert solver.main(['--level', 'L2', '--seed', '1234',
                        '--policy', 'mic_agent.policies.column_l2_rk4:l2_rk4_fixed_sweep',
                        '--calibration-factor', '2.9134793674407256',
                        '--out', str(tmp_path / 'l2_reject.json')]) == 2
    assert not solver.calls


def test_shipped_lock_missing_l3_plugin_fallback_is_unscaled(solver, tmp_path, monkeypatch):
    def missing_l3(spec):
        if spec == 'mic_agent.policies.column_l3:l3_rk4_fixed_sweep':
            raise ModuleNotFoundError('No module named column_l3', name='mic_agent.policies.column_l3')
        pytest.fail(f'unexpected spec {spec!r}')

    out = tmp_path / 'l3_missing.json'
    with monkeypatch.context() as mp:
        mp.setattr(adapter, 'load_policy_entrypoint', missing_l3)
        assert solver.main(['--level', 'L3', '--local', '--seed', '1234', '--out', str(out)]) == 0
        assert validate_submission_payload(json.loads(out.read_text()))['estimates'] == solver._nominal('L3')
        assert solver.main(['--level', 'L3', '--local', '--seed', '1234',
                            '--calibration-factor', '1', '--out', str(out)]) == 0
        calls_before_reject = len(solver.calls)
        assert solver.main(['--level', 'L3', '--local', '--seed', '1234',
                            '--calibration-factor', '1.0067391996880706',
                            '--out', str(tmp_path / 'l3_reject.json')]) == 2
        assert len(solver.calls) == calls_before_reject

    # Explicit nominal_prior_baseline with the real shipped lock is also unscaled (c = 1.0).
    out_explicit = tmp_path / 'l3_explicit_baseline.json'
    assert solver.main(['--level', 'L3', '--local', '--seed', '1234', '--policy', BASELINE,
                        '--calibration-factor', '1', '--out', str(out_explicit)]) == 0
    assert validate_submission_payload(json.loads(out_explicit.read_text()))['estimates'] == solver._nominal('L3')
    calls_before_reject2 = len(solver.calls)
    assert solver.main(['--level', 'L3', '--local', '--seed', '1234', '--policy', BASELINE,
                        '--calibration-factor', '1.0067391996880706',
                        '--out', str(tmp_path / 'l3_reject2.json')]) == 2
    assert len(solver.calls) == calls_before_reject2 == 3


def test_organizer_full_range_seeds_allowed_while_internal_guard_intact(monkeypatch):
    """Organizer CLI (allow_practice_seed + allow_protected_seed) accepts seeds 3, 7, and 1042 without weakening B-1."""
    for s in (3, 7, 1042):
        fake = _FakeModules(server_seed=s, server_level='L1')
        bo = open_native_backend('oracle', 'L1', s, allow_practice_seed=True, allow_protected_seed=True,
                                 import_module=fake)
        assert bo.kind == 'oracle' and bo.seed == s
        bc = open_native_backend('client', 'L1', s, url='http://127.0.0.1:8790', timeout_s=600.0,
                                 allow_practice_seed=True, allow_protected_seed=True, import_module=fake)
        assert bc.kind == 'client' and bc.seed == s
    # Negative seeds, mismatched server seeds, and MIC_BENCH_SALT are still rejected in organizer mode.
    fake_bad = _FakeModules(server_seed=3, server_level='L1')
    with pytest.raises(SeedGuardError):
        open_native_backend('oracle', 'L1', -1, allow_practice_seed=True, allow_protected_seed=True,
                            import_module=fake_bad)
    with pytest.raises(SeedGuardError, match='differs'):
        open_native_backend('client', 'L1', 7, allow_practice_seed=True, allow_protected_seed=True,
                            import_module=fake_bad)
    with monkeypatch.context() as mp:
        mp.setenv('MIC_BENCH_SALT', 'x')
        with pytest.raises(SeedGuardError, match='SALT'):
            open_native_backend('oracle', 'L1', 3, allow_practice_seed=True, allow_protected_seed=True,
                                import_module=fake_bad)
    # Internal B-1 benchmark guards remain unchanged when allow_protected_seed is False.
    for denied in (3, 7):
        with pytest.raises(SeedGuardError, match='denied'):
            open_native_backend('oracle', 'L1', denied, allow_practice_seed=True, import_module=fake_bad)
        with pytest.raises(SeedGuardError, match='denied'):
            guard_seed('L1', denied, allow_practice_seed=True, allow_protected_seed=True)


def test_stalled_http_server_enforces_hard_deadline_and_records_spend(solver, tmp_path, monkeypatch):
    """MF-1 regression: a stalled HTTP /call cannot exceed deadline even with client timeout=600 s; fallback JSON keeps true spend."""
    import base64
    import http.server
    import threading
    import urllib.request
    import zlib

    mock_col = SyntheticMockColumn('L1', 60, flavor='client')
    release_stall = threading.Event()
    acquire_calls = {'n': 0}

    class _StallingRPCHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            if self.path != '/call':
                self.send_error(404)
                return
            nbytes = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(nbytes).decode('utf8'))
            method, kwargs = body['method'], body.get('args', {})
            if method == 'acquire':
                acquire_calls['n'] += 1
                if acquire_calls['n'] >= 2:
                    release_stall.wait(timeout=15.0)
                    return
                rep = mock_col.acquire(**kwargs)
                img = rep.pop('image')
                rep['image_b64'] = base64.b64encode(zlib.compress(img.tobytes())).decode('ascii')
                rep['shape'] = list(img.shape)
                rep['dtype'] = str(img.dtype)
                result = rep
            else:
                result = getattr(mock_col, method)(**kwargs)
            payload = json.dumps({'ok': True, 'result': result}).encode('utf8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    class _HTTPColumnClient:
        def __init__(self, host='127.0.0.1', port=8790, timeout=600.0):
            self.url = f'http://{host}:{port}/call'
            self.timeout = timeout

        def call(self, method, **args):
            req = urllib.request.Request(self.url, data=json.dumps({'method': method, 'args': args}).encode('utf8'),
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out = json.loads(resp.read())
            if not out.get('ok'):
                raise RuntimeError(out.get('error'))
            return out['result']

        def info(self): return self.call('info')
        def state(self): return self.call('state')
        def nominal(self): return self.call('nominal')
        def hidden_parameters(self): return self.call('hidden_parameters')
        def set_lens(self, name, excitation): return self.call('set_lens', name=name, excitation=excitation)
        def set_deflector(self, name, x, y): return self.call('set_deflector', name=name, x=x, y=y)
        def set_specimen(self, inserted): return self.call('set_specimen', inserted=inserted)
        def set_ht_offset(self, volts): return self.call('set_ht_offset', volts=volts)
        def reset(self): return self.call('reset')

        def acquire(self, exposure_s=0.01, binning=8):
            r = self.call('acquire', exposure_s=exposure_s, binning=binning)
            raw = zlib.decompress(base64.b64decode(r.pop('image_b64')))
            r['image'] = np.frombuffer(raw, dtype=np.dtype(r.pop('dtype'))).reshape(tuple(r.pop('shape')))
            return r

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _StallingRPCHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Direct NativeColumnPolicyEnv + run_native_policy against stalled HTTP server (client timeout=600 s).
        client = _HTTPColumnClient('127.0.0.1', port, timeout=600.0)
        t0 = time.monotonic()
        env = NativeColumnPolicyEnv(client, 'L1', seed=60, max_acquisitions=100.0,
                                    deadline=t0 + 2.0, safety_margin=0.0)

        def _two_acquire_policy(facade):
            assert facade.act('acquire', exposure_s=0.01, binning=8)['ok']
            facade.act('acquire', exposure_s=0.01, binning=8)  # stalls server; must abort < 2.0 s
            return nominal_prior_baseline(facade)

        with pytest.raises(adapter.TimeMarginReached):
            run_native_policy(_two_acquire_policy, env)
        wall = time.monotonic() - t0
        assert wall < 2.0, f'stalled HTTP exceeded hard deadline: {wall:.2f} s'
        assert env.time_exhausted and env.void
        assert env.acquisitions_used == 2 and env.budget_used > 0.0
        assert client.timeout == 600.0  # restored after clamped call

        # 2. End-to-end solve.py CLI writes refreshed atomic fallback JSON with true spend and exits 0 < time_limit.
        mock_col.acquisitions = 0
        acquire_calls['n'] = 0
        out = tmp_path / 'stalled_l1.json'

        def _open_http(_args, _deadline):
            return adapter.NativeBackend('client', _HTTPColumnClient('127.0.0.1', port, timeout=600.0), 'L1', 60)

        with monkeypatch.context() as mp:
            mp.setattr(solver, 'MARGIN_S', 0.0)
            mp.setattr(solver, '_open', _open_http)
            mp.setattr(solver, '_policy', lambda _a: _two_acquire_policy)
            mp.setattr(solver, '_calibration', lambda _a, _p: 1.0)
            t1 = time.monotonic()
            rc = solver.main(['--level', 'L1', '--seed', '60', '--url', f'http://127.0.0.1:{port}',
                              '--time-limit', '2.0', '--out', str(out)])
            wall_cli = time.monotonic() - t1
        assert rc == 0 and wall_cli < 2.0
        saved = validate_submission_payload(json.loads(out.read_text()))
        assert saved['images'] == 2 and saved['acquisitions'] > 0.0
        assert saved['estimates'] == solver._nominal('L1')
    finally:
        release_stall.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_hard_deadline_itimer_interrupts_stalled_policy_compute():
    """Hard ITIMER_REAL guard interrupts a policy hanging in Python compute even when backend has no socket timeout."""
    import signal

    col = SyntheticMockColumn('L1', 60, flavor='oracle')
    t0 = time.monotonic()
    env = NativeColumnPolicyEnv(col, 'L1', seed=60, max_acquisitions=100.0,
                                deadline=t0 + 1.2, safety_margin=0.0)
    prev = signal.getsignal(signal.SIGALRM)

    def _hanging_policy(facade):
        assert facade.act('acquire', exposure_s=0.01, binning=8)['ok']
        time.sleep(10.0)
        return nominal_prior_baseline(facade)

    with pytest.raises(adapter.TimeMarginReached):
        run_native_policy(_hanging_policy, env)
    wall = time.monotonic() - t0
    assert wall < 1.25
    assert env.time_exhausted and env.void and env.acquisitions_used == 1
    assert signal.getsignal(signal.SIGALRM) == prev


def test_stalled_startup_through_real_open_enforces_deadline_and_keeps_refusal_retry(solver, tmp_path, monkeypatch):
    """MF-1 Round-2 closure: real solve._open -> open_native_backend bounds stalled startup info()/state() strictly below deadline."""
    import http.server
    import signal
    import sys
    import threading
    import types
    import urllib.request

    assert adapter.STARTUP_IDENTITY_TIMEOUT_S == 30.0
    assert adapter.STARTUP_IDENTITY_TIMEOUT_S < solver.MARGIN_S

    release_stall = threading.Event()
    calls = {'info': 0}

    class _StallingStartupHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            nbytes = int(self.headers.get('Content-Length', '0'))
            body = json.loads(self.rfile.read(nbytes).decode('utf8'))
            if body['method'] == 'info':
                calls['info'] += 1
                release_stall.wait(timeout=15.0)
                return
            self.send_error(500)

    class _RawHTTPClient:
        def __init__(self, host='127.0.0.1', port=8790, timeout=600.0):
            self.url = f'http://{host}:{port}/call'
            self.timeout = timeout

        def call(self, method, **args):
            req = urllib.request.Request(self.url, data=json.dumps({'method': method, 'args': args}).encode('utf8'),
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())['result']

        def info(self): return self.call('info')
        def state(self): return self.call('state')

    fake_pkg = types.ModuleType('mlm3')
    fake_oracle = types.ModuleType('mlm3.column_oracle')
    fake_client_mod = types.ModuleType('mlm3.column_oracle.client')
    fake_client_mod.ColumnClient = _RawHTTPClient

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _StallingStartupHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    prev = signal.getsignal(signal.SIGALRM)
    try:
        out = tmp_path / 'stalled_startup.json'
        with monkeypatch.context() as mp:
            mp.setattr(adapter, 'open_native_backend', open_native_backend)
            mp.setattr(adapter, 'STARTUP_IDENTITY_TIMEOUT_S', 1.0)
            mp.setattr(solver, '_find_packages', lambda: None)
            mp.setitem(sys.modules, 'mlm3', fake_pkg)
            mp.setitem(sys.modules, 'mlm3.column_oracle', fake_oracle)
            mp.setitem(sys.modules, 'mlm3.column_oracle.client', fake_client_mod)
            # Runs through the REAL solve._open -> open_native_backend (no _open mock), with client_timeout=600 s.
            t0 = time.monotonic()
            rc = solver.main(['--level', 'L1', '--seed', '60', '--url', f'http://127.0.0.1:{port}',
                              '--time-limit', '121.0', '--client-timeout', '600.0', '--out', str(out)])
            wall = time.monotonic() - t0
        assert rc == 1
        assert wall < 1.5, f'stalled startup exceeded guard: {wall:.2f} s'
        assert calls['info'] == 1  # stalled timeout is NOT retried (refusal-only retry preserved)
        saved = validate_submission_payload(json.loads(out.read_text()))
        assert saved['images'] == 0 and saved['acquisitions'] == 0.0
        assert saved['estimates'] == solver._nominal('L1')
        assert signal.getsignal(signal.SIGALRM) == prev

        # Explicit deadline parameter on open_native_backend clamps even tighter than STARTUP_IDENTITY_TIMEOUT_S.
        calls['info'] = 0
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, 'mlm3', fake_pkg)
            mp.setitem(sys.modules, 'mlm3.column_oracle', fake_oracle)
            mp.setitem(sys.modules, 'mlm3.column_oracle.client', fake_client_mod)
            t1 = time.monotonic()
            with pytest.raises(NativeAdapterError):
                open_native_backend('client', 'L1', 60, url=f'http://127.0.0.1:{port}', timeout_s=600.0,
                                    allow_practice_seed=True, allow_protected_seed=True, deadline=t1 + 0.8)
            assert time.monotonic() - t1 < 1.1
        assert signal.getsignal(signal.SIGALRM) == prev
    finally:
        release_stall.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
