"""Native organiser submission adapter for Challenge 2.4 (``SPEC-2.4-L3-04``).

Drives a policy written against the ``env`` interface of :mod:`mic_agent.column_instrument` (``first_observation``,
``act(name, **params)``, ``time_left_s()``, ``timed(bucket)``, ``report(**values)``) on one of the organisers' native column backends, and
turns its estimates into a JSON file of the schema read by ``mlm3.column_oracle.score``::

    {"team": "...", "level": "L1", "seed": 3, "acquisitions": 56.0, "images": 112, "seconds": 42.0,
     "estimates": {"element": {"param": [value, sigma_1]}},
     "identifiability": {"element.param": "well" | "coarse" | "not"}}

Backends (all reached only through their public methods; nothing upstream is copied here, rule L-2):

* ``option_a``: ``ColumnControl(open_titan(level, seed))`` -- the TEM twin over AutoScript, or its in-process fallback.
* ``client``:   ``ColumnClient(host, port, timeout)`` -- the HTTP column server (timeout >= 300 s, enforced).
* ``oracle``:   ``ColumnOracle(level, seed)`` -- the column in-process.
* ``mock``:     :class:`SyntheticMockColumn` -- a synthetic stand-in, never a column model (tests and CLI smoke runs).

Contract rules (``knowledge/specs/SPEC_2_4_l2_l3_design_audit.md`` §3):

1. Return values of ``set_lens`` / ``set_deflector`` / ``set_specimen`` / ``set_ht_offset`` are never read
   (``ColumnControl`` answers with the oracle's full ``state()``, which carries the seed; ``ColumnOracle`` with a scalar or
   tuple). Commands and the L3 ``lens_dir`` hysteresis branch are tracked here, by :class:`NativeCommandLedger`, and
   every command is confirmed against an independent ``state()`` read before the ledger commits it.
2. The policy action ``reset_commands`` maps to ``col.reset()`` and nothing else.
3. ``info()`` is optional (``ColumnOracle`` has none): fall back to ``state()`` and the planned 3000 full acquisition budget. The
   backend's identity (level, seed) and acquisition counter must agree across ``info()`` and ``state()`` before any
   action, and the counter is re-checked after every command and image.
4. ``nominal()`` is cut down to the public :data:`NOMINAL_GEOMETRY` keys (``peak_field_T_at_1``, ``kind``,
   ``diameter_um`` and unknown elements are dropped) and checked against the public table.

The policy receives a :class:`PolicyFacade`: ``first_observation``, ``act``, ``time_left_s``, ``timed`` and ``report`` only. The facade
holds no attribute or closure reference to the backend, the env or raw backend state. Any backend failure voids the
session and surfaces as a fresh :class:`NativeAdapterError` with a fixed message, raised outside every ``except`` block
so neither ``__context__`` nor ``__cause__`` carries the backend's exception.

Isolation note: the native runner calls the policy in this process. A policy that imports this module can still reach
the session registry, and for ``oracle`` / option A's in-process fallback the column itself lives in this interpreter.
This route is for writing submissions, not for leak-proof benchmarking (use
:func:`mic_agent.column_instrument.run_isolated_column_policy` for that).
"""
from __future__ import annotations

import errno
import importlib
import itertools
import json
import math
import os
import re
import signal
import tempfile
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
from urllib.error import URLError
from urllib.parse import urlparse

import numpy as np

from .column_instrument import (
    ACQUISITION_CEILING,
    BINNINGS,
    BURNED_SEEDS,
    CAMERA_PX,
    DEFLECTOR_RANGE,
    DEFLECTORS,
    EXPOSURE_RANGE_S,
    HIDDEN_PARAMETERS,
    HT_RANGE_V,
    LENS_RANGE,
    LENSES,
    MIN_QUALITY_COUNTS,
    NOMINAL_GEOMETRY,
    PRACTICE_BLOCKS,
    PROTECTED_FROM,
    QUARANTINED_SEEDS,
    ColumnInversionTask,
    _ACTIONS,
    _validate_params,
    prior_scale,
)
from .instrument import ActionError

__all__ = [
    'AdapterConfigError', 'BACKENDS', 'DEFAULT_BUDGET', 'DEFAULT_MAX_STEPS', 'EXPECTED_PARAMETER_COUNTS',
    'IDENTIFIABILITY_LABELS', 'MIN_CLIENT_TIMEOUT_S', 'NativeAdapterError', 'NativeBackend', 'NativeColumnPolicyEnv',
    'NativeCommandLedger', 'NativeRunResult', 'NativeConnectionRefused', 'TimeMarginReached', 'PolicyFacade',
    'SeedGuardError', 'SubmissionValidationError',
    'SyntheticMockColumn', 'cost', 'build_submission_payload', 'check_client_timeout', 'classify_seed',
    'count_label_disagreements', 'derive_identifiability', 'guard_seed', 'identifiability_label',
    'load_policy_entrypoint', 'nominal_prior_baseline', 'open_native_backend', 'public_nominal_geometry',
    'read_backend_identity', 'run_native_policy', 'validate_submission_payload', 'write_submission_json',
]

DEFAULT_BUDGET = float(ACQUISITION_CEILING)
_MISSING = object()
# Amendment 3 §6.3 caps native exposure independently of the cost formula.
_NATIVE_EXPOSURE = (EXPOSURE_RANGE_S[0], 5.0)
_ACQUIRE_SPEC = next(a for a in _ACTIONS if a.name == 'acquire')
_PARAMS = deepcopy(_ACQUIRE_SPEC.parameters)
_PARAMS['properties']['exposure_s']['maximum'] = _NATIVE_EXPOSURE[1]
_NATIVE_ACQUIRE = replace(_ACQUIRE_SPEC, parameters=_PARAMS)
DEFAULT_MAX_STEPS = 5000                                 # L2/L3 block designs need far more than the L1 default 1000
MIN_CLIENT_TIMEOUT_S = 300.0                             # direct ray tracing (mapB is None) can take minutes
STARTUP_IDENTITY_TIMEOUT_S = 30.0                        # info()/state() metadata RPCs never ray-trace (< solve.MARGIN_S)
IDENTIFIABILITY_LABELS = ('well', 'coarse', 'not')
WELL_BELOW, COARSE_BELOW = 0.10, 0.50                    # reported sigma / prior sigma thresholds
EXPECTED_PARAMETER_COUNTS = {'L1': 18, 'L2': 33, 'L3': 52}
BACKENDS = ('option_a', 'client', 'oracle', 'mock')
SUBMISSION_KEYS = ('team', 'level', 'seed', 'acquisitions', 'images', 'seconds', 'estimates', 'identifiability')
_FRAME_FLOATS = ('pixel_size_m', 'exposure_s', 'electrons', 'beam_current_A')
_NOMINAL_ABS_TOL = 1e-6                                  # mm / mT per unit / deg: upstream computes z as e.z * 1e3
_UINT32_MAX = 2 ** 32 - 1
_STOPPED = 'the episode was stopped after a backend failure'

assert all(len([p for ps in HIDDEN_PARAMETERS[k].values() for p in ps]) == n
           for k, n in EXPECTED_PARAMETER_COUNTS.items())


class NativeAdapterError(RuntimeError):
    """The episode cannot continue or cannot be trusted. Messages are fixed text written by this module."""


class NativeConnectionRefused(NativeAdapterError):
    """Sanitised connection refusal. Retry only while opening a client."""


class TimeMarginReached(TimeoutError):
    """Stop requesting actions and return the best estimates available."""


class SeedGuardError(ValueError):
    """A column ID was refused by the seed registry guard."""


class AdapterConfigError(ValueError):
    """A caller-side configuration error. Messages are fixed text written by this module."""


class SubmissionValidationError(ValueError):
    """A submission does not match the ``score.py`` schema. ``problems`` lists every failed check (keys sanitised)."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        shown = '; '.join(self.problems[:8]) + (f'; ... (+{len(self.problems) - 8} more)' if len(problems) > 8 else '')
        super().__init__(f'invalid submission: {shown}')


# Names of the public schema: the only external keys ever echoed in a diagnostic.
_KNOWN_NAMES = frozenset(
    set(SUBMISSION_KEYS) | set(NOMINAL_GEOMETRY) | {p for ps in HIDDEN_PARAMETERS['L3'].values() for p in ps}
    | {f'{el}.{p}' for el, ps in HIDDEN_PARAMETERS['L3'].items() for p in ps})


def _safe_key(key: Any) -> str:
    """Echo an external key only if it is a name of the public schema (element, parameter, ``element.param`` or a
    top-level submission key); every other key, however harmless it looks, becomes ``<unknown>``."""
    return key if isinstance(key, str) and key in _KNOWN_NAMES else '<unknown>'


def _plain_int(value: Any) -> bool:
    """An ``int`` that is not a ``bool`` (``False == 0`` and ``3.0 == 3`` must not pass as counters or seeds)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_level(level: Any) -> bool:
    return isinstance(level, str) and level in HIDDEN_PARAMETERS


def _attempt(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[bool, Any]:
    """Run ``fn``; on any exception return ``(False, None)``. The exception is dropped when this frame returns, so
    a caller that raises afterwards raises outside any handler and its error carries no ``__context__``."""
    try:
        return True, fn(*args, **kwargs)
    except Exception:
        return False, None


def _backend_call(col: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    try:
        return getattr(col, method)(*args, **kwargs)
    except Exception as exc:
        cause = exc.reason if isinstance(exc, URLError) else exc
        refused = isinstance(cause, ConnectionRefusedError) or (
            isinstance(cause, OSError) and cause.errno == errno.ECONNREFUSED)
    # Drop backend exception context, including any server address.
    if refused:
        raise NativeConnectionRefused('backend connection refused')
    raise NativeAdapterError(f'backend {method} failed; episode stopped')


# ---------------------------------------------------------------- command ledger with L3 hysteresis
@dataclass
class NativeCommandLedger:
    """Adapter-side copy of every command, including the hysteresis branch of each lens.

    Mirrors the pinned oracle's state machine (``oracle.py`` ``set_lens`` / ``reset``): the excitation is clipped to
    ``[0, 2]``; a rise sets ``lens_dir = +1``, a fall ``-1``, and an exactly equal value (also a repeated clip to 0.0 or
    2.0) keeps the branch. ``reset`` moves every lens to 1.0 through that same rule, so a lens already at 1.0 keeps
    its branch. Deflectors, specimen and HT offset go back to nominal on reset.
    """
    lens: dict[str, float] = field(default_factory=lambda: dict.fromkeys(LENSES, 1.0))
    direction: dict[str, int] = field(default_factory=lambda: dict.fromkeys(LENSES, 1))
    deflector: dict[str, list[float]] = field(default_factory=lambda: {n: [0.0, 0.0] for n in DEFLECTORS})
    specimen: bool = True
    ht_offset: float = 0.0

    def set_lens(self, name: str, excitation: float) -> float:
        if name not in self.lens:
            raise ActionError('set_lens: name is invalid or out of range')
        v = min(max(float(excitation), LENS_RANGE[0]), LENS_RANGE[1])
        if v > self.lens[name]:
            self.direction[name] = 1
        elif v < self.lens[name]:
            self.direction[name] = -1
        self.lens[name] = v
        return v

    def apply(self, action: str, p: dict[str, Any]) -> 'NativeCommandLedger':
        """A new ledger with ``action`` applied; ``self`` is unchanged (commit only after the backend confirmed it)."""
        new = deepcopy(self)
        if action == 'set_lens':
            new.set_lens(p['name'], p['excitation'])
        elif action == 'set_deflector':
            new.deflector[p['name']] = [float(np.clip(p['x'], *DEFLECTOR_RANGE)), float(np.clip(p['y'], *DEFLECTOR_RANGE))]
        elif action == 'set_specimen':
            new.specimen = bool(p['inserted'])
        elif action == 'set_ht_offset':
            new.ht_offset = float(np.clip(p['volts'], *HT_RANGE_V))
        elif action == 'reset_commands':
            for name in LENSES:
                new.set_lens(name, 1.0)
            new.deflector, new.specimen, new.ht_offset = {n: [0.0, 0.0] for n in DEFLECTORS}, True, 0.0
        else:
            raise ActionError('unknown action')
        return new

    def public(self) -> dict[str, Any]:
        """Same keys and layout as ``ColumnInstrument.state()`` commands."""
        return {'lens_excitation': dict(self.lens), 'lens_direction': dict(self.direction),
                'deflector': {k: list(v) for k, v in self.deflector.items()}, 'specimen_inserted': self.specimen,
                'ht_offset_V': self.ht_offset}

    def matches_backend_state(self, st: dict) -> bool:
        """Does a backend ``state()`` report exactly these commands? (``state()`` has no ``lens_dir``.)"""
        def close(a: Any, b: float) -> bool:
            x = _finite_number(a)
            return x is not None and abs(x - b) <= 1e-12

        lens, defl = st.get('lens'), st.get('deflector')
        if not isinstance(lens, dict) or not isinstance(defl, dict):
            return False
        if any(not close(lens.get(n), self.lens[n]) for n in LENSES):
            return False
        for n in DEFLECTORS:
            xy = defl.get(n)
            if not isinstance(xy, (list, tuple)) or len(xy) != 2 or not all(map(close, xy, self.deflector[n])):
                return False
        spec = st.get('specimen_in')
        return isinstance(spec, (bool, np.bool_)) and bool(spec) == self.specimen and close(st.get('ht_offset_V'),
                                                                                         self.ht_offset)


# ---------------------------------------------------------------- public nominal geometry
def public_nominal_geometry(raw: Any, *, verify: bool = True) -> dict[str, dict[str, float]]:
    """Copy only the public :data:`NOMINAL_GEOMETRY` keys out of ``raw`` (a backend's ``nominal()``).

    Drops ``peak_field_T_at_1``, ``kind``, ``diameter_um`` and every element or key not in the public table. With
    ``verify`` the values must equal the public table (within 1e-6), so a backend cannot slip as-built numbers in.
    The returned dict is always a fresh copy of the public table's numbers, never the backend's objects.
    """
    if not isinstance(raw, dict):
        raise NativeAdapterError('backend nominal() is not a mapping')
    out: dict[str, dict[str, float]] = {}
    for element, keys in NOMINAL_GEOMETRY.items():
        entry = raw.get(element)
        if not isinstance(entry, dict):
            raise NativeAdapterError('backend nominal() lacks a public element')
        out[element] = {}
        for key, expected in keys.items():
            value = _finite_number(entry.get(key))
            if value is None:
                raise NativeAdapterError('backend nominal() has a non-numeric or non-finite public value')
            if verify and abs(value - expected) > _NOMINAL_ABS_TOL:
                raise NativeAdapterError('backend nominal() differs from the public design table')
            out[element][key] = float(expected) if verify else value
    return out


# ---------------------------------------------------------------- identifiability and calibration
def identifiability_label(ratio: float) -> str:
    """``well`` below 0.10, ``coarse`` in [0.10, 0.50), ``not`` at 0.50 and above or when not finite."""
    r = _finite_number(ratio)
    if r is None or r < 0.0:
        return 'not'
    return 'well' if r < WELL_BELOW else ('coarse' if r < COARSE_BELOW else 'not')


def derive_identifiability(estimates_raw: dict, level: str) -> dict[str, str]:
    """Labels from the sigma in each supplied pair. Pass calibrated pairs for submission."""
    if not _is_level(level):
        raise AdapterConfigError('level must be L1, L2 or L3')
    labels = {}
    for element, params in HIDDEN_PARAMETERS[level].items():
        group = estimates_raw.get(element) if isinstance(estimates_raw, dict) else None
        for param in params:
            pair = group.get(param) if isinstance(group, dict) else None
            s_raw = _finite_number(pair[1]) if isinstance(pair, (list, tuple)) and len(pair) == 2 else None
            ratio = abs(s_raw) / prior_scale(param, NOMINAL_GEOMETRY[element]) if s_raw is not None else math.inf
            labels[f'{element}.{param}'] = identifiability_label(ratio)
    return labels


def count_label_disagreements(policy_labels: Any, derived: dict[str, str]) -> int:
    """How many policy-reported labels differ from the reported sigma-derived ones (diagnostic only; never used)."""
    if not isinstance(policy_labels, dict):
        return 0
    return sum(1 for k, v in derived.items() if k in policy_labels and policy_labels[k] != v)


def _finite_number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    try:
        value = float(value)
    except (OverflowError, ValueError):
        return None
    return value if math.isfinite(value) else None


def build_submission_payload(level: str, estimates: dict, *, team: str, seed: int, acquisitions: float,
                             images: int | None = None, seconds: float = 0.0, c_cal: float = 1.0,
                             repairs: list[str] | None = None) -> dict[str, Any]:
    """Build and validate one ``score.py`` submission.

    ``estimates`` holds the policy's raw ``{el: {par: [value, s_raw]}}``. The exported sigma is ``c_cal * s_raw``
    (``c_cal >= 1``, frozen on ``calibration_dev``, protocol §4.2). Identifiability labels are derived **only** from the
    reported ``sigma / prior_scale``; policy-reported labels are never used, so they cannot
    contradict the exported uncertainties. Strict by default. Pass a list to record missing or invalid
    pairs replaced with the public prior (already on the final scale). Extra keys remain errors.
    """
    if not _is_level(level):
        raise SubmissionValidationError(['level must be L1, L2 or L3'])
    c = _finite_number(c_cal)
    if c is None or c < 1.0:
        raise SubmissionValidationError(['calibration factor c_cal must be a finite number >= 1.0'])
    if not isinstance(estimates, dict):
        raise SubmissionValidationError(['estimates must be an object'])
    problems: list[str] = []
    hidden = HIDDEN_PARAMETERS[level]
    for element in estimates:
        if not isinstance(element, str) or element not in hidden:
            problems.append(f'estimates: unexpected element {_safe_key(element)}')
        elif not isinstance(estimates[element], dict):
            if repairs is None:
                problems.append(f'estimates: {element} must be an object')
        else:
            problems += [f'estimates: unexpected parameter {element}.{_safe_key(p)}'
                         for p in estimates[element] if not isinstance(p, str) or p not in hidden[element]]
    out_est: dict[str, dict[str, list[float]]] = {}
    for element, params in hidden.items():
        for param in params:
            key = f'{element}.{param}'
            group = estimates.get(element)
            pair = group.get(param) if isinstance(group, dict) else None
            if isinstance(pair, np.ndarray):
                pair = pair.tolist()
            if pair is None:
                problem = f'estimates: missing {key}'
            elif not isinstance(pair, (list, tuple)) or len(pair) != 2:
                problem = f'estimates: {key} must be [value, sigma]'
            else:
                value, s_raw = _finite_number(pair[0]), _finite_number(pair[1])
                if value is None or s_raw is None or not math.isfinite(c * s_raw):
                    problem = f'estimates: {key} must be finite numbers'
                elif s_raw <= 0.0:
                    problem = f'estimates: {key} sigma must be > 0'
                else:
                    out_est.setdefault(element, {})[param] = [value, c * s_raw]
                    continue
            if repairs is None:
                problems.append(problem)
            else:
                repairs.append(key)
                nominal = NOMINAL_GEOMETRY[element]
                out_est.setdefault(element, {})[param] = [nominal.get(param, 0.0), prior_scale(param, nominal)]
    if problems:
        raise SubmissionValidationError(problems)
    payload = {'team': team, 'level': level, 'seed': seed, 'acquisitions': acquisitions, 'estimates': out_est,
               'images': acquisitions if images is None else images,  # legacy integer calls
               'seconds': seconds, 'identifiability': derive_identifiability(out_est, level)}
    return validate_submission_payload(payload, level=level)


def validate_submission_payload(payload: Any, *, level: str | None = None) -> dict[str, Any]:
    """Fail-closed check of one submission against the ``score.py`` schema; returns a normalised copy.

    Checks: exactly the eight top-level keys; non-empty ``team``; ``level`` a string in L1/L2/L3 (and equal to ``level``
    if given); nonnegative integer seed and images, finite seconds and full acquisitions (at most 3000); every hidden parameter of the
    level present as ``[finite value, finite sigma > 0]`` with no extra element or parameter (18 / 33 / 52); one label
    in ``well`` / ``coarse`` / ``not`` for every ``element.param`` and no other key. Problem texts never echo an
    external key unless it is allowlisted.
    """
    if not isinstance(payload, dict):
        raise SubmissionValidationError(['submission must be a JSON object'])
    if level is not None and not _is_level(level):
        raise SubmissionValidationError(['expected level must be L1, L2 or L3'])
    problems: list[str] = []
    keys = set(payload)
    problems += [f'missing top-level key {k}' for k in SUBMISSION_KEYS if k not in keys]
    problems += [f'unexpected top-level key {_safe_key(k)}' for k in keys - set(SUBMISSION_KEYS)]
    team = payload.get('team')
    if not isinstance(team, str) or not team.strip():
        problems.append('team must be a non-empty string')
    lvl = payload.get('level')
    if not _is_level(lvl):
        problems.append('level must be L1, L2 or L3')
        raise SubmissionValidationError(problems)
    if level is not None and lvl != level:
        problems.append(f'level {lvl} differs from the expected {level}')
    seed = payload.get('seed')
    if type(seed) is not int or seed < 0:
        problems.append('seed must be a non-negative integer')
    images = payload.get('images')
    if type(images) is not int or images < 0:
        problems.append('images must be a non-negative integer')
    seconds = _finite_number(payload.get('seconds'))
    if seconds is None or seconds < 0:
        problems.append('seconds must be finite and non-negative')
    acq = _finite_number(payload.get('acquisitions'))
    if acq is None or acq < 0:
        problems.append('acquisitions must be finite and non-negative')
    elif acq > ACQUISITION_CEILING:
        problems.append(f'acquisitions exceed the {ACQUISITION_CEILING} budget')
    hidden = HIDDEN_PARAMETERS[lvl]
    expected_keys = {f'{el}.{p}' for el, ps in hidden.items() for p in ps}
    estimates = payload.get('estimates')
    norm_est: dict[str, dict[str, list[float]]] = {}
    if not isinstance(estimates, dict):
        problems.append('estimates must be an object')
    else:
        for element, params in estimates.items():
            if not isinstance(element, str) or element not in hidden:
                problems.append(f'estimates: unexpected element {_safe_key(element)}')
                continue
            if not isinstance(params, dict):
                problems.append(f'estimates: {element} must be an object')
                continue
            for param, pair in params.items():
                if not isinstance(param, str) or param not in hidden[element]:
                    problems.append(f'estimates: unexpected parameter {element}.{_safe_key(param)}')
                    continue
                key = f'{element}.{param}'
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    problems.append(f'estimates: {key} must be [value, sigma]')
                    continue
                value, sigma = _finite_number(pair[0]), _finite_number(pair[1])
                if value is None or sigma is None:
                    problems.append(f'estimates: {key} must be finite numbers')
                elif sigma <= 0.0:
                    problems.append(f'estimates: {key} sigma must be > 0')
                else:
                    norm_est.setdefault(element, {})[param] = [value, sigma]
        present = {f'{el}.{p}' for el, ps in estimates.items() if isinstance(el, str) and el in hidden
                   and isinstance(ps, dict) for p in ps if isinstance(p, str) and p in hidden[el]}
        problems += [f'estimates: missing {k}' for k in sorted(expected_keys - present)]
    ident = payload.get('identifiability')
    if not isinstance(ident, dict):
        problems.append('identifiability must be an object')
    else:
        problems += [f'identifiability: unexpected key {_safe_key(k)}' for k in ident
                     if not isinstance(k, str) or k not in expected_keys]
        problems += [f'identifiability: missing {k}' for k in sorted(expected_keys - set(ident))]
        problems += [f'identifiability: {k} has an invalid label' for k, v in ident.items()
                     if isinstance(k, str) and k in expected_keys
                     and not (isinstance(v, str) and v in IDENTIFIABILITY_LABELS)]
    if problems:
        raise SubmissionValidationError(problems)
    expected = derive_identifiability(norm_est, lvl)
    inconsistent = [f'identifiability: {_safe_key(k)} disagrees with reported sigma'
                    for k, label in expected.items() if ident[k] != label]
    if inconsistent:
        raise SubmissionValidationError(inconsistent)
    n = sum(len(v) for v in norm_est.values())
    if n != EXPECTED_PARAMETER_COUNTS[lvl]:                   # unreachable unless the tables above drift
        raise SubmissionValidationError([f'expected {EXPECTED_PARAMETER_COUNTS[lvl]} parameters, got {n}'])
    ordered_est = {el: {p: norm_est[el][p] for p in ps} for el, ps in hidden.items()}
    ordered_ident = {f'{el}.{p}': ident[f'{el}.{p}'] for el, ps in hidden.items() for p in ps}
    return {'team': team.strip(), 'level': lvl, 'seed': seed, 'acquisitions': round(acq, 3),
            'images': images, 'seconds': round(seconds, 1), 'estimates': ordered_est,
            'identifiability': ordered_ident}


def write_submission_json(payload: dict, out: str | Path) -> Path:
    """Validate, then write atomically (temporary file in the same directory, fsync, ``os.replace``)."""
    checked = validate_submission_payload(payload)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + out.name + '.', suffix='.tmp', dir=str(out.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as fh:
            json.dump(checked, fh, indent=1, allow_nan=False)
            fh.write('\n')
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, out)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out


# ---------------------------------------------------------------- seed guard, identity and backend loader
def classify_seed(level: str, seed: Any) -> str:
    """Registry class of a column ID: denied, design_dev, calibration_dev, internal_holdback, protected, unregistered."""
    if type(seed) is not int or seed < 0 or seed in BURNED_SEEDS or seed in QUARANTINED_SEEDS:
        return 'denied'
    if seed >= PROTECTED_FROM:
        return 'protected'
    for lvl, blocks in PRACTICE_BLOCKS.items():
        for split, block in blocks.items():
            if seed in block:
                return split if lvl == level else f'{lvl}:{split}'
    return 'unregistered'


def guard_seed(level: str, seed: Any, *, allow_practice_seed: bool = False, allow_protected_seed: bool = False) -> int:
    """Refuse opening a real column by accident (rule B-1).

    Burned / quarantined / malformed IDs are always refused. Every other ID opens a real column only when asked for
    explicitly: ``allow_practice_seed`` for registered practice blocks and unregistered IDs below 1000, and in
    addition ``allow_protected_seed`` for IDs >= 1000. ``MIC_BENCH_SALT`` is refused, as in the evaluator.
    """
    if os.environ.get('MIC_BENCH_SALT'):
        raise SeedGuardError('MIC_BENCH_SALT is incompatible with explicit column IDs')
    if not _is_level(level):
        raise SeedGuardError('level must be L1, L2 or L3')
    kind = classify_seed(level, seed)
    if kind == 'denied':
        raise SeedGuardError('column ID is permanently denied')
    if not allow_practice_seed:
        raise SeedGuardError(f'opening a real column ({kind}) needs an explicit --allow-practice-seed')
    if kind == 'protected' and not allow_protected_seed:
        raise SeedGuardError('column IDs >= 1000 also need an explicit --allow-protected-seed')
    return seed


def cost(exposure_s: float = 0.01, binning: int = 8) -> float:
    """Full acquisitions charged for one image under EDMORE PR #11."""
    exposure = _finite_number(exposure_s)
    if exposure is None or exposure <= 0 or not _plain_int(binning) or binning <= 0:
        raise AdapterConfigError('invalid exposure or binning')
    return max(1, math.floor(exposure / 5.0 + 1e-9)) / math.sqrt(binning)


def _check_charge(key: str, value: float, expected: float, diagnostics: list[str] | None) -> None:
    if abs(value - expected) > max(0.05, 0.05 * expected):
        raise NativeAdapterError('backend acquisition accounting disagrees with the ledger')
    warning = f'backend rounding difference in {key}, using reported spend when available'
    if diagnostics is not None and not math.isclose(value, expected, rel_tol=1e-12) and warning not in diagnostics:
        diagnostics.append(warning)


def _accounting(*reports: dict, diagnostics: list[str] | None = None) -> dict[str, float]:
    """Merge optional numeric fields. None means uncapped only for budget."""
    fields = {}
    for report in reports:
        for key in ('budget', 'budget_used', 'cost'):
            if key not in report or (key == 'budget' and report[key] is None):
                continue
            value = _finite_number(report[key])
            if value is None or value < 0 or (key != 'budget_used' and value == 0):
                raise NativeAdapterError('backend reports malformed acquisition accounting')
            if key in fields and fields[key] != value:
                if key == 'budget':
                    raise NativeAdapterError('backend accounting fields disagree')
                _check_charge(key, value, fields[key], diagnostics)
            fields[key] = value
    return fields


def read_backend_identity(col: Any, diagnostics: list[str] | None = None) -> dict[str, Any]:
    """Cross-check public identity and accounting. Only an absent info method is optional.
    A missing or None budget (open_titan or a server without --budget) defaults to 3000.
    """
    ok, method = _attempt(getattr, col, 'info', _MISSING)
    if not ok or (method is not _MISSING and not callable(method)):
        raise NativeAdapterError('backend identity is unverifiable (invalid info method)')
    info = {} if method is _MISSING else _backend_call(col, 'info')
    st = _backend_call(col, 'state')
    if not isinstance(st, dict) or not isinstance(info, dict):
        raise NativeAdapterError('backend identity is unverifiable (malformed info/state)')
    level, seed, used = st.get('level'), st.get('seed'), st.get('acquisitions')
    if not (_is_level(level) and _plain_int(seed) and seed >= 0 and _plain_int(used) and used >= 0):
        raise NativeAdapterError('backend identity is unverifiable (state lacks level, seed or counter)')
    for key, value, typed in (('level', level, _is_level), ('seed', seed, _plain_int),
                              ('acquisitions', used, _plain_int)):
        if key in info and not (typed(info[key]) and info[key] == value):
            raise NativeAdapterError('backend info() and state() disagree on level, seed or counter')
    fields = _accounting(info, st, diagnostics=diagnostics)
    if 'budget_used' in fields and ((used == 0) != (fields['budget_used'] == 0)
                                    or fields['budget_used'] > fields.get('budget', DEFAULT_BUDGET) + 5.01e-7):
        raise NativeAdapterError('backend image and budget counters disagree')
    remaining = None
    if info.get('time_limit_s') is not None and info.get('elapsed_s', 0) is not None:
        limit = _finite_number(info['time_limit_s'])
        elapsed = _finite_number(info.get('elapsed_s', 0))
        if limit is None or limit <= 0 or elapsed is None or elapsed < 0:
            raise NativeAdapterError('invalid backend clock')
        remaining = limit - elapsed
    return {'level': level, 'seed': seed, 'acquisitions': used, 'state': st, 'time_left': remaining,
            'budget': DEFAULT_BUDGET, 'explicit_budget': 'budget' in fields, **fields}


def check_client_timeout(col: Any, minimum_s: float = MIN_CLIENT_TIMEOUT_S) -> list[str]:
    """Problems with an HTTP client's **effective** timeout: missing, non-finite or below ``minimum_s``."""
    _, timeout = _attempt(getattr, col, 'timeout')
    t = _finite_number(timeout)
    if t is None:
        return ['client timeout is missing or not a finite number']
    if t < minimum_s:
        return [f'client timeout is below the required {minimum_s:.0f} s']
    return []


def _parse_url(url: Any) -> tuple[str, str, int]:
    """Use host and port like ColumnClient, ignoring any path suffix. Never echo URL components in errors."""
    error = AdapterConfigError('client url must look like http://host:port')
    if not isinstance(url, str) or re.search(r'[\s\x00-\x1f\x7f?#\\]', url):
        raise error
    ok, parsed = _attempt(urlparse, url)
    if not ok or parsed.scheme not in ('http', 'https') or '@' in parsed.netloc or '%' in parsed.netloc:
        raise error
    ok, port = _attempt(lambda: parsed.port)
    host = parsed.hostname
    if not ok or not host or port == 0 or parsed.netloc.endswith(':'):
        raise error
    if ':' in host:
        host = f'[{host}]'
    elif not all(re.fullmatch(r'[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?', part) for part in host.split('.')):
        raise error
    if parsed.netloc.lower() != host + (f':{port}' if port else ''):
        raise error
    return parsed.scheme, host, port or 8790


def _import_first(names: tuple[str, ...], import_module: Callable[[str], Any]) -> Any:
    for name in names:
        ok, mod = _attempt(import_module, name)
        if ok:
            return mod
    raise NativeAdapterError('organiser column package is not importable (install MLM3_Challenges + EDMORE)')


@dataclass
class NativeBackend:
    """An opened backend. ``seed`` (verified against the backend) is for the submission file only."""
    kind: str
    col: Any = field(repr=False)
    level: str
    seed: int = field(repr=False)
    warnings: list[str] = field(default_factory=list)


def _guard_backend_seed(level: str, seed: Any, *, allow_practice_seed: bool = False,
                        allow_protected_seed: bool = False) -> int:
    """Apply B-1 seed guards internally, while accepting all non-negative seeds in organizer CLI mode."""
    if allow_practice_seed and allow_protected_seed:
        if os.environ.get('MIC_BENCH_SALT'):
            raise SeedGuardError('MIC_BENCH_SALT is incompatible with explicit column IDs')
        if not _is_level(level):
            raise SeedGuardError('level must be L1, L2 or L3')
        if type(seed) is not int or seed < 0:
            raise SeedGuardError('column ID is permanently denied')
        return seed
    return guard_seed(level, seed, allow_practice_seed=allow_practice_seed, allow_protected_seed=allow_protected_seed)


@contextmanager
def _startup_identity_guard(col: Any, budget_s: float):
    """Bound startup metadata RPCs (``info``/``state``) by socket timeout and POSIX ``ITIMER_REAL``."""
    per_rpc = max(0.05, budget_s * 0.5)
    ok_t, orig = _attempt(getattr, col, 'timeout', _MISSING)
    orig_num = _finite_number(orig) if ok_t and orig is not _MISSING else None
    clamped = orig_num is not None and orig_num > per_rpc
    if clamped:
        _attempt(setattr, col, 'timeout', per_rpc)
    use_alarm = (hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer')
                 and threading.current_thread() is threading.main_thread())
    prev_handler = prev_timer = None
    if use_alarm:
        def _on_startup_alarm(_signum: int, _frame: Any) -> None:
            raise TimeMarginReached('startup identity deadline reached')

        prev_handler = signal.getsignal(signal.SIGALRM)
        prev_timer = signal.getitimer(signal.ITIMER_REAL)
        signal.signal(signal.SIGALRM, _on_startup_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(0.05, budget_s))
    try:
        yield
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
            if prev_timer != (0.0, 0.0):
                signal.setitimer(signal.ITIMER_REAL, *prev_timer)
        if clamped:
            _attempt(setattr, col, 'timeout', orig_num)


def open_native_backend(kind: str, level: str, seed: int | None = None, *, url: str = 'http://127.0.0.1:8790',
                        timeout_s: float = 600.0, prefer: str = 'edmore', twin_host: str = '127.0.0.1',
                        twin_port: int = 7524, allow_practice_seed: bool = False, allow_protected_seed: bool = False,
                        mock_flavor: str = 'oracle', deadline: float | None = None,
                        import_module: Callable[[str], Any] = importlib.import_module) -> NativeBackend:
    """Open one backend and verify its identity. Never calls ``truth()``.

    * ``option_a``: ``ColumnControl(open_titan(level, seed, prefer=...))``; seed guarded before opening.
    * ``client``: ``ColumnClient(host, port, timeout)`` with ``timeout >= 300 s`` (no bypass; the constructed client's
      effective ``timeout`` is checked too). The server's seed comes from ``info()`` and ``state()``, which must agree,
      must equal ``seed`` if given, and is guarded like a local one.
    * ``oracle``: ``ColumnOracle(level, seed)``; seed guarded before opening.
    * ``mock``: :class:`SyntheticMockColumn` (``mock_flavor`` oracle / client / control); any non-negative seed.

    Every backend's reported level and seed are cross-checked (:func:`read_backend_identity`) before it is returned.
    """
    if kind not in BACKENDS:
        raise AdapterConfigError('backend must be one of ' + ', '.join(BACKENDS))
    if not _is_level(level):
        raise AdapterConfigError('level must be L1, L2 or L3')
    if seed is not None and type(seed) is not int:
        raise SeedGuardError('seed must be a plain integer')
    guard = dict(allow_practice_seed=allow_practice_seed, allow_protected_seed=allow_protected_seed)
    warnings: list[str] = []
    if kind == 'mock':
        if seed is None or seed < 0:
            raise SeedGuardError('mock backend needs a non-negative integer seed')
        if mock_flavor not in ('oracle', 'client', 'control'):
            raise AdapterConfigError('mock flavor must be oracle, client or control')
        col = SyntheticMockColumn(level, seed, flavor=mock_flavor)
    elif kind in ('oracle', 'option_a'):
        if seed is None:
            raise SeedGuardError(f'backend {kind} needs an explicit seed')
        _guard_backend_seed(level, seed, **guard)
        if kind == 'oracle':
            mod = _import_first(('mlm3.column_oracle', 'tem_twin3.column_oracle'), import_module)
            col = _backend_call(mod, 'ColumnOracle', level, seed)
        else:
            mod = _import_first(('mlm3.column_oracle.twin',), import_module)
            twin = _backend_call(mod, 'open_titan', level, seed, prefer=prefer, host=twin_host, port=int(twin_port))
            col = _backend_call(mod, 'ColumnControl', twin)
    else:                                                 # client
        t = _finite_number(timeout_s)
        if t is None or t < MIN_CLIENT_TIMEOUT_S:
            raise AdapterConfigError(f'client timeout must be a finite number >= {MIN_CLIENT_TIMEOUT_S:.0f} s')
        scheme, host, port = _parse_url(url)
        mod = _import_first(('mlm3.column_oracle.client', 'tem_twin3.column_oracle.client'), import_module)
        col = _backend_call(mod, 'ColumnClient', host=host, port=port, timeout=t)
        if scheme == 'https':
            # ColumnClient constructs a plain HTTP /call endpoint. Never downgrade TLS.
            ok, endpoint = _attempt(getattr, col, 'url')
            secure = f'https://{host}:{port}/call'
            if (not ok or endpoint != f'http://{host}:{port}/call'
                    or not _attempt(setattr, col, 'url', secure)[0]
                    or _attempt(getattr, col, 'url') != (True, secure)):
                raise NativeAdapterError('client cannot configure HTTPS')
        problems = check_client_timeout(col)
        if problems:
            raise NativeAdapterError(problems[0])
    if kind == 'client':
        budget = min(t, STARTUP_IDENTITY_TIMEOUT_S)
        if deadline is not None:
            rem = deadline - time.monotonic()
            headroom = min(5.0, max(0.05, rem * 0.25)) if rem > 0.0 else 0.0
            if rem - headroom <= 0.0:
                raise TimeMarginReached('wall-clock deadline reached before startup')
            budget = min(budget, max(0.05, rem - headroom))
        with _startup_identity_guard(col, budget):
            identity = read_backend_identity(col, warnings)
    else:
        identity = read_backend_identity(col, warnings)
    if identity['level'] != level:
        raise NativeAdapterError('backend level differs from the requested level')
    if seed is not None and identity['seed'] != seed:
        raise SeedGuardError('requested seed differs from the backend column')
    if kind == 'client':
        _guard_backend_seed(level, identity['seed'], **guard)  # the server chose the column: guard what it reports
    return NativeBackend(kind, col, level, identity['seed'], warnings)


# ---------------------------------------------------------------- the policy's facade
_SESSIONS: dict[int, 'NativeColumnPolicyEnv'] = {}       # token -> env; never an attribute of a facade
_TOKENS = itertools.count(1)


def _session(token: int) -> 'NativeColumnPolicyEnv':
    env = _SESSIONS.get(token)
    if env is None:
        raise NativeAdapterError('the policy session is closed')
    return env


class PolicyFacade:
    """All a policy gets: ``first_observation``, ``act(name, **params)``, ``time_left_s()``, ``timed(bucket)``, ``report(**values)``.

    Holds only an integer token and a copy of the first observation (``__slots__``, frozen); the env and backend are
    looked up in a module registry, never stored on the facade or in a closure.
    """
    __slots__ = ('_token', 'first_observation')

    def __init__(self, token: int, first_observation: dict) -> None:
        object.__setattr__(self, '_token', token)
        object.__setattr__(self, 'first_observation', first_observation)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError('the policy facade is read-only')

    def __delattr__(self, name: str) -> None:
        raise AttributeError('the policy facade is read-only')

    def __repr__(self) -> str:
        return 'PolicyFacade()'

    def act(self, name: str, /, **params: Any) -> dict[str, Any]:
        return _session(self._token).act(name, **params)

    def time_left_s(self) -> float:
        """Seconds until the deadline, including the safety margin."""
        return _session(self._token).time_left()

    @contextmanager
    def timed(self, bucket: str):
        """``with env.timed('design_s')`` / ``'solve_s'``: self-reported time."""
        start = time.perf_counter()
        try:
            yield
        finally:
            env = _SESSIONS.get(self._token)
            if env is not None:
                env._add_time(bucket, time.perf_counter() - start)

    def report(self, **values: Any) -> None:
        """Attach JSON diagnostics. ``ref_identifiability`` is kept as a diagnostic only."""
        _session(self._token)._add_report(values)


# ---------------------------------------------------------------- evaluator-side env
class NativeColumnPolicyEnv:
    """Evaluator-side session on one native backend; hand only :meth:`facade` to a policy.

    ``act`` returns ``{ok, error, summary, image_key, state, arrays}`` like ``column_instrument._PolicyEnv``. Commands
    are validated with the evaluator's own schema (``out_of_range='reject'``, the default, matches ``ColumnInstrument``;
    ``'clip'`` clips to the command ranges first, as the oracle itself does). ``seed`` is the column the caller
    expects; it is compared with what the backend reports and never shown to the policy.
    """

    def __init__(self, col: Any, level: str, *, seed: int, max_acquisitions: float | None = None,
                 deadline: float | None = None, safety_margin: float = 120.0,
                 max_steps: int = DEFAULT_MAX_STEPS, out_of_range: str = 'reject', verify_nominal: bool = True) -> None:
        if not _is_level(level):
            raise AdapterConfigError('level must be L1, L2 or L3')
        if type(seed) is not int or seed < 0:
            raise AdapterConfigError('seed must be a non-negative int')
        if type(max_steps) is not int or max_steps < 1:
            raise AdapterConfigError('max_steps must be a positive int')
        if out_of_range not in ('reject', 'clip'):
            raise AdapterConfigError("out_of_range must be 'reject' or 'clip'")
        if max_acquisitions is not None:
            max_acquisitions = _finite_number(max_acquisitions)
            if max_acquisitions is None or not 0 < max_acquisitions <= ACQUISITION_CEILING:
                raise AdapterConfigError('invalid full acquisition budget')
        if ((deadline is not None and _finite_number(deadline) is None)
                or _finite_number(safety_margin) is None or safety_margin < 0):
            raise AdapterConfigError('invalid deadline or safety margin')
        self._deadline, self._margin = deadline, safety_margin
        self.time_exhausted = False
        self.budget_used = 0.0
        self._expected_spend = 0.0
        self._last_cost = None
        self.__col = col
        self.__seed = seed
        self.level, self.max_steps, self._out_of_range = level, max_steps, out_of_range
        self.warnings: list[str] = []
        self.void = False
        self._ledger = NativeCommandLedger()
        self._used = self._steps = self._rejected = 0
        self.policy_report: dict[str, Any] = {}
        self.timings = {'design_s': 0.0, 'solve_s': 0.0}
        self._token: int | None = None
        self._initializing = True
        try:
            identity = self._identity()
            self._backend_used0 = identity['acquisitions']
            self._check_start_state(identity['state'])
            self._initial_spend = identity.get('budget_used', self._backend_used0)
            self._fractional = 'budget_used' in identity
            self._server_budget = identity['budget']
            # Older capped servers also enforce an integer image count.
            self._image_limit = (self._server_budget - self._backend_used0
                                 if identity['explicit_budget'] and not self._fractional else math.inf)
            cap = self._server_budget - self._initial_spend
            if max_acquisitions is not None:
                cap = min(cap, max_acquisitions)
            self.max_acquisitions = max(0, min(cap, ACQUISITION_CEILING))
            self._check_hidden_parameters()
            self._nominal = public_nominal_geometry(self._call('nominal'), verify=verify_nominal)
        except NativeAdapterError:
            self.void = True
            raise
        finally:
            self._initializing = False
        self.task = {'name': ColumnInversionTask.name, 'description': ColumnInversionTask.description,
                     'level': level, 'max_steps': max_steps, 'max_acquisitions': self.max_acquisitions}
        hidden = HIDDEN_PARAMETERS[level]
        summary = {
            'level': level, 'nominal_geometry': deepcopy(self._nominal), 'lenses': list(LENSES),
            'deflectors': list(DEFLECTORS), 'parameters': {k: list(v) for k, v in hidden.items()},
            'parameter_scales': {k: {p: prior_scale(p, NOMINAL_GEOMETRY[k]) for p in v} for k, v in hidden.items()},
            'ranges': {'excitation': list(LENS_RANGE), 'deflector_units': list(DEFLECTOR_RANGE),
                       'ht_offset_V': list(HT_RANGE_V), 'exposure_s': list(_NATIVE_EXPOSURE),
                       'binning': list(BINNINGS)}, 'step_dose': 0.0, **self._budget()}
        self.first_observation = {'ok': True, 'error': None, 'summary': summary, 'image_key': None,
                                  'state': self.state(), 'arrays': {}}

    # -- backend access (private; every failure voids) ------------------------------------
    def _fatal(self, message: str) -> NativeAdapterError:
        self.void = True
        return NativeAdapterError(message)

    def _deadline_headroom(self, remaining: float) -> float:
        return min(5.0, max(0.05, remaining * 0.25)) if remaining > 0.0 else 0.0

    @contextmanager
    def _clamped_timeout(self):
        if self._deadline is None:
            yield None, 0.0
            return
        remaining = self._deadline - time.monotonic()
        headroom = self._deadline_headroom(remaining)
        cap = remaining - headroom
        if cap <= 0.0:
            if self._initializing:
                yield None, 0.0
                return
            self.time_exhausted = True
            self.void = True
            raise TimeMarginReached('wall-clock deadline reached')
        col = self.__col
        ok_t, orig = _attempt(getattr, col, 'timeout', _MISSING)
        orig_num = _finite_number(orig) if ok_t and orig is not _MISSING else None
        clamped = orig_num is not None and orig_num > cap
        if clamped:
            _attempt(setattr, col, 'timeout', max(0.05, cap))
        try:
            yield max(0.05, cap), headroom
        finally:
            if clamped:
                _attempt(setattr, col, 'timeout', orig_num)

    def _hit_hard_deadline(self, started: float, cap: float | None, headroom: float) -> bool:
        if self.time_exhausted:
            return True
        if self._deadline is None or cap is None:
            return False
        after_rem = self._deadline - time.monotonic()
        elapsed = time.monotonic() - started
        return after_rem <= headroom + min(0.5, headroom) or elapsed >= max(0.0, cap - 0.1)

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        col = self.__col
        started = time.monotonic()
        with self._clamped_timeout() as (cap, headroom):
            ok, result = _attempt(lambda: getattr(col, method)(*args, **kwargs))
        if not ok:
            if self._hit_hard_deadline(started, cap, headroom):
                self.time_exhausted = True
                self.void = True
                raise TimeMarginReached('wall-clock deadline reached during backend call')
            raise self._fatal(f'backend {method} failed; episode stopped')      # raised outside any handler
        return result

    def _identity(self) -> dict[str, Any]:
        col = self.__col
        started = time.monotonic()
        with self._clamped_timeout() as (cap, headroom):
            ok, identity = _attempt(read_backend_identity, col, self.warnings)
        if not ok:
            if self._hit_hard_deadline(started, cap, headroom):
                self.time_exhausted = True
                self.void = True
                raise TimeMarginReached('wall-clock deadline reached during backend identity check')
            raise self._fatal('backend identity could not be verified; episode stopped')
        if identity['level'] != self.level or identity['seed'] != self.__seed:
            raise self._fatal('backend reports a different level or column than requested')
        if identity['time_left'] is not None:
            server_end = time.monotonic() + identity['time_left']
            self._deadline = min(self._deadline, server_end) if self._deadline is not None else server_end
        return identity

    def time_left(self) -> float:
        remaining = math.inf if self._deadline is None else self._deadline - time.monotonic()
        ok, clock = _attempt(getattr, self.__col, 'time_left', _MISSING)
        if not ok:
            raise self._fatal('backend clock failed')
        if clock is not _MISSING and clock is not None:
            raw = self._call('time_left')
            if raw is None or (isinstance(raw, (float, np.floating)) and raw == math.inf):
                return remaining
            value = _finite_number(raw)
            if value is None:
                raise self._fatal('invalid backend clock')
            remaining = min(remaining, value)
        return remaining

    def check_time(self) -> None:
        if self.time_left() <= self._margin:
            self.time_exhausted = True
            raise TimeMarginReached('time safety margin reached')

    def _check_accounting(self, report: dict, *, identity: bool = False) -> None:
        fields = _accounting(report)
        if (fields.get('budget', self._server_budget) != self._server_budget
                or (identity and self._fractional and 'budget_used' not in fields)):
            raise self._fatal('backend acquisition accounting disagrees with the ledger')
        if 'cost' in fields and self._last_cost is not None:
            _check_charge('cost', fields['cost'], self._last_cost, self.warnings)
        if 'budget_used' in fields:
            spent = fields['budget_used'] - self._initial_spend
            if spent < 0:
                raise self._fatal('backend spend decreased below the starting balance')
            # Keep an independent unrounded total so repeated errors cannot compound unchecked.
            _check_charge('budget_used', spent, self._expected_spend, self.warnings)
            self.budget_used = spent

    def _check_start_state(self, st: dict) -> None:
        """The backend must start at nominal commands (the ledger assumes it). An L3 column that already took images
        may have lenses on an unknown hysteresis branch, so it is refused; at L1/L2 hysteresis is not hidden."""
        if not NativeCommandLedger().matches_backend_state(st):
            raise self._fatal('backend is not at nominal commands; start from a fresh column')
        if self._backend_used0:
            if self.level == 'L3':
                raise self._fatal('L3 column already has acquisitions; lens hysteresis branches are unknown')
            self.warnings.append('backend already had acquisitions before this session')

    def _check_hidden_parameters(self) -> None:
        ok, method = _attempt(getattr, self.__col, 'hidden_parameters', _MISSING)
        if not ok:
            raise self._fatal('backend hidden parameters unavailable')
        if method is _MISSING:
            return
        reported = self._call('hidden_parameters')
        ok, got = _attempt(lambda: {k: set(v) for k, v in reported.items()})
        if not ok:
            raise self._fatal('backend hidden_parameters() is malformed')
        if got != {k: set(v) for k, v in HIDDEN_PARAMETERS[self.level].items()}:
            raise self._fatal('backend hidden parameters do not match the requested level')

    def _confirm(self, ledger: NativeCommandLedger) -> None:
        """Independent ``state()`` read: same column, same commands, no unlogged images."""
        identity = self._identity()
        self._check_accounting(identity, identity=True)
        if not ledger.matches_backend_state(identity['state']):
            raise self._fatal('backend state disagrees with the command ledger; episode stopped')
        if identity['acquisitions'] != self._backend_used0 + self._used:
            raise self._fatal('backend acquisition counter disagrees with the ledger; episode stopped')

    # -- policy-facing behaviour ---------------------------------------------------------
    def facade(self) -> PolicyFacade:
        """The restricted object to hand to a policy (one per session)."""
        if self.void:
            raise NativeAdapterError(_STOPPED)
        if self._token is None:
            self._token = next(_TOKENS)
            _SESSIONS[self._token] = self
        return PolicyFacade(self._token, deepcopy(self.first_observation))

    def close(self) -> None:
        """End the policy session: the facade stops working."""
        if self._token is not None:
            _SESSIONS.pop(self._token, None)

    def _add_time(self, bucket: Any, seconds: float) -> None:
        if isinstance(bucket, str):
            self.timings[bucket] = self.timings.get(bucket, 0.0) + seconds

    def _add_report(self, values: dict[str, Any]) -> None:
        self.policy_report.update(values)

    def _budget(self) -> dict[str, float]:
        return {'acquisitions_used': self.budget_used,
                'remaining_acquisitions': max(0.0, self.max_acquisitions - self.budget_used)}

    def state(self) -> dict[str, Any]:
        return {**self._ledger.public(), **self._budget()}

    @property
    def acquisitions_used(self) -> int:
        return self._used

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def rejected_calls(self) -> int:
        return self._rejected

    def _reply(self, summary: dict | None, error: str | None, arrays: dict | None = None,
               image_key: str | None = None) -> dict[str, Any]:
        if summary is None:
            return {'ok': False, 'error': error, 'summary': {}, 'image_key': None, 'state': self.state(), 'arrays': {}}
        return {'ok': True, 'error': None, 'summary': {**summary, **self._budget()}, 'image_key': image_key,
                'state': self.state(), 'arrays': arrays or {}}

    @staticmethod
    def _clip(params: dict[str, Any]) -> dict[str, Any]:
        bounds = {'excitation': LENS_RANGE, 'x': DEFLECTOR_RANGE, 'y': DEFLECTOR_RANGE, 'volts': HT_RANGE_V,
                  'exposure_s': _NATIVE_EXPOSURE}
        out = dict(params)
        for key, (lo, hi) in bounds.items():
            v = _finite_number(out.get(key)) if key in out else None
            if v is not None:
                out[key] = min(max(v, lo), hi)
        return out

    def act(self, name: str, /, **params: Any) -> dict[str, Any]:
        """One policy action. Rejections return ``ok=False``; any backend failure voids and raises."""
        if self.void:
            raise NativeAdapterError(_STOPPED)
        self._steps += 1
        reply = rejected = fatal = None
        try:
            if self._steps > self.max_steps:
                raise ActionError('step budget spent')
            spec = next((s for s in _ACTIONS if s.name == name), None) if isinstance(name, str) else None
            if spec is None:
                raise ActionError('unknown action')
            self.check_time()
            if name == 'acquire':
                spec = _NATIVE_ACQUIRE
            values = _validate_params(spec, self._clip(params) if self._out_of_range == 'clip' else params)
            reply = (self._acquire(values['exposure_s'], values['binning']) if name == 'acquire'
                     else self._command(name, values))
        except TimeMarginReached:
            raise
        except ActionError as exc:                # fixed texts from this module and the evaluator's schema check
            rejected = str(exc)
        except NativeAdapterError as exc:         # fixed texts from this module
            fatal = str(exc)
        except Exception:
            fatal = 'internal adapter error; episode stopped'
        if fatal is not None:
            raise self._fatal(fatal)              # fresh, outside the handler: no __context__ / __cause__
        if rejected is not None:
            self._rejected += 1
            return self._reply(None, rejected)
        return reply

    def _command(self, action: str, p: dict[str, Any]) -> dict[str, Any]:
        target = self._ledger.apply(action, p)
        if action == 'set_lens':
            self._call('set_lens', p['name'], float(p['excitation']))          # return value ignored (rule 1)
        elif action == 'set_deflector':
            self._call('set_deflector', p['name'], float(p['x']), float(p['y']))
        elif action == 'set_specimen':
            self._call('set_specimen', bool(p['inserted']))
        elif action == 'set_ht_offset':
            self._call('set_ht_offset', float(p['volts']))
        elif action == 'reset_commands':
            self._call('reset')                                                 # rule 2: exactly col.reset()
        self._confirm(target)                                                   # commit only what the backend shows
        self._ledger = target
        return self._reply({'commands': target.public(), 'step_dose': 0.0}, None)

    @staticmethod
    def _checked_frame(r: Any, exposure_s: float, binning: int) -> tuple[np.ndarray, dict[str, float]] | None:
        """The image and frame numbers, or ``None`` if anything is malformed (SF-3)."""
        try:
            npx = CAMERA_PX // binning
            image = np.asarray(r['image'])
            frame = {k: _finite_number(r[k]) for k in _FRAME_FLOATS}
            got_binning = r['binning']
            if (image.ndim != 2 or image.shape != (npx, npx) or image.dtype.kind not in 'ui'
                    or any(v is None for v in frame.values())
                    or isinstance(got_binning, (bool, np.bool_)) or not isinstance(got_binning, (int, np.integer))
                    or int(got_binning) != binning
                    or not math.isclose(frame['exposure_s'], exposure_s, rel_tol=1e-12, abs_tol=0.0)
                    or frame['electrons'] <= 0 or frame['pixel_size_m'] <= 0 or frame['beam_current_A'] < 0
                    or int(image.min()) < 0 or int(image.max()) > _UINT32_MAX):
                return None
            return np.array(image, dtype='<u4', copy=True), frame      # writable private copy
        except Exception:
            return None

    def _acquire(self, exposure_s: float, binning: int) -> dict[str, Any]:
        charge = cost(exposure_s, binning)
        if (self._used + 1 > self._image_limit or
                self.budget_used + charge > self.max_acquisitions + 1e-9):
            raise ActionError('acquire: the acquisition budget is spent')
        self._used += 1                                  # charged before it runs: a failure can only over-count
        self.budget_used = min(self.max_acquisitions, self.budget_used + charge)
        self._expected_spend += charge
        self._last_cost = charge
        r = self._call('acquire', exposure_s=float(exposure_s), binning=int(binning))   # never a seed keyword
        checked = self._checked_frame(r, float(exposure_s), int(binning))
        if checked is None:
            raise self._fatal('backend returned a malformed frame; episode stopped')
        self._check_accounting(r)
        if 'acquisitions' in r and (not _plain_int(r['acquisitions'])
                                    or r['acquisitions'] != self._backend_used0 + self._used):
            raise self._fatal('backend returned an inconsistent image count')
        self._confirm(self._ledger)                      # counter moved by exactly one, commands unchanged
        image, frame = checked
        total = int(image.sum(dtype=np.uint64))
        summary = {'commands': self._ledger.public(), 'pixel_size_m': frame['pixel_size_m'], 'binning': binning,
                   'exposure_s': float(exposure_s), 'beam_current_A': frame['beam_current_A'],
                   'electrons': frame['electrons'], 'step_dose': frame['electrons'], 'total_counts': total,
                   'quality_ok': total >= MIN_QUALITY_COUNTS}
        return self._reply(summary, None, {'camera': image}, 'camera')

    # -- evaluator side ------------------------------------------------------------------
    def reconcile(self) -> int:
        """Final check: same column, and the backend counter moved by exactly the ledger's count (both info() and
        state() when available). Missing or conflicting counters fail closed."""
        if self.void:
            raise NativeAdapterError(_STOPPED)
        identity = self._identity()
        if identity['acquisitions'] - self._backend_used0 != self._used:
            raise self._fatal('backend and ledger acquisition counts differ; submission refused')
        try:
            self._check_accounting(identity, identity=True)
        except NativeAdapterError:
            self.void = True
            raise
        return self._used


# ---------------------------------------------------------------- running a policy
@dataclass
class NativeRunResult:
    estimates: dict
    policy_report: dict
    acquisitions: int  # image count, as in backend state()
    budget_used: float
    steps: int
    rejected_calls: int
    timings: dict
    warnings: list[str]


def load_policy_entrypoint(spec: str, import_module: Callable[[str], Any] = importlib.import_module) -> Callable:
    """Resolve a module:callable from the Challenge 2.4 policy modules."""
    if not isinstance(spec, str) or spec.count(':') != 1:
        raise AdapterConfigError("policy must be given as 'module:callable'")
    module_name, attr = spec.split(':')
    if not module_name or not attr.isidentifier():
        raise AdapterConfigError("policy must be given as 'module:callable'")
    if module_name == 'mic_agent.column_submission_adapter':
        module = import_module('mic_agent.column_submission_adapter')
    elif module_name == 'mic_agent.policies.column_inversion':
        module = import_module('mic_agent.policies.column_inversion')
    elif module_name == 'mic_agent.policies.column_l2_rk4':
        module = import_module('mic_agent.policies.column_l2_rk4')
    elif module_name == 'mic_agent.policies.column_l3':
        try:
            import mic_agent.policies.column_l3 as module
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            raise ModuleNotFoundError('Optional L3 policy is unavailable', name=module_name) from exc
    else:
        raise AdapterConfigError('unsupported policy module')
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise AdapterConfigError('policy entrypoint is not callable')
    return fn


@contextmanager
def _hard_deadline_timer(env: NativeColumnPolicyEnv):
    """Enforce ``env._deadline`` via POSIX ``ITIMER_REAL`` on the main thread (defense-in-depth over socket clamping)."""
    if (env._deadline is None or not hasattr(signal, 'SIGALRM') or not hasattr(signal, 'setitimer')
            or threading.current_thread() is not threading.main_thread()):
        yield
        return
    remaining = env._deadline - time.monotonic()
    headroom = env._deadline_headroom(remaining)
    budget = remaining - headroom * 0.5
    if budget <= 0.0:
        env.time_exhausted = True
        env.void = True
        raise TimeMarginReached('wall-clock deadline reached')

    def _on_alarm(_signum: int, _frame: Any) -> None:
        env.time_exhausted = True
        env.void = True
        raise TimeMarginReached('hard wall-clock deadline reached')

    prev_handler = signal.getsignal(signal.SIGALRM)
    prev_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.05, budget))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *prev_timer)


def run_native_policy(policy_fn: Callable[[Any], dict], env: NativeColumnPolicyEnv) -> NativeRunResult:
    """Run ``policy_fn(facade)``, close the facade, reconcile the acquisition count, return raw estimates + report."""
    start = time.perf_counter()
    with _hard_deadline_timer(env):
        env.check_time()
        facade = env.facade()
        try:
            estimates = policy_fn(facade)
        finally:
            env.close()
        if env.void and env.time_exhausted:
            raise TimeMarginReached('wall-clock deadline reached')
        if env.void:                                         # also when the policy swallowed the adapter's error
            raise NativeAdapterError(_STOPPED)
        used = env.reconcile()
    timings = {**env.timings, 'wall_s': time.perf_counter() - start}
    return NativeRunResult(estimates if isinstance(estimates, dict) else {}, dict(env.policy_report), used, env.budget_used,
                           env.steps, env.rejected_calls, timings, list(env.warnings))


def nominal_prior_baseline(env: Any) -> dict[str, dict[str, list[float]]]:
    """Level-generic B-5 simple baseline: nominal design values with prior 1-sigma, zero acquisitions."""
    summary = env.first_observation['summary']
    out = {el: {p: [float(summary['nominal_geometry'][el][p]) if p != 'hysteresis' else 0.0,
                    float(summary['parameter_scales'][el][p])] for p in ps}
           for el, ps in summary['parameters'].items()}
    env.report(arm='nominal_prior_baseline', ref_identifiability=derive_identifiability(out, summary['level']))
    return out


# ---------------------------------------------------------------- synthetic backend
class SyntheticMockColumn:
    """Synthetic in-memory backend with the native method names. It is **not** a column model.

    ``flavor`` picks the upstream reply style: ``'oracle'`` (no ``info()``, scalar/tuple returns, ``state()`` with
    seed), ``'client'`` (``info()`` with budget, seed and count) or ``'control'`` (``info()``, every setter returns the
    full ``state()`` dict). It plants its seed in replies, as the real ones do, so adapters can be checked for leaks.
    It has no ``truth()``.
    """

    def __init__(self, level: str, seed: int, *, flavor: str = 'oracle', budget: int | None = None,
                 spot_px: float = 3.0) -> None:
        if flavor not in ('oracle', 'client', 'control'):
            raise ValueError('flavor must be oracle, client or control')
        self.level, self._seed, self.flavor, self._budget, self._spot = level, int(seed), flavor, budget, spot_px
        self.lens, self.lens_dir = dict.fromkeys(LENSES, 1.0), dict.fromkeys(LENSES, 1)
        self.deflector = {n: (0.0, 0.0) for n in DEFLECTORS}
        self.specimen_in, self.ht_offset_V, self.acquisitions = True, 0.0, 0
        self.calls: list[str] = []
        if flavor != 'oracle':
            self.info = self._info

    def _info(self) -> dict:
        self.calls.append('info')
        return {'level': self.level, 'seed': self._seed, 'budget': self._budget, 'acquisitions': self.acquisitions,
                'nominal_column': 'synthetic', 'camera': 'synthetic'}

    def _state(self) -> dict:
        return {'level': self.level, 'seed': self._seed, 'lens': dict(self.lens),
                'deflector': {k: list(v) for k, v in self.deflector.items()}, 'specimen_in': self.specimen_in,
                'ht_offset_V': self.ht_offset_V, 'acquisitions': self.acquisitions}

    def _ret(self, scalar: Any) -> Any:
        return self._state() if self.flavor == 'control' else scalar

    def state(self) -> dict:
        self.calls.append('state')
        return self._state()

    def nominal(self) -> dict:
        self.calls.append('nominal')
        out = {}
        for el, vals in NOMINAL_GEOMETRY.items():
            kind = 'lens' if el in LENSES else ('deflector' if el in DEFLECTORS else 'aperture')
            out[el] = {'kind': kind, **vals}
            if kind == 'lens':
                out[el]['peak_field_T_at_1'] = 1.2345
            if kind == 'aperture':
                out[el]['diameter_um'] = 70.0
        out['objective_aperture'] = {'kind': 'aperture', 'z_mm': 905.0, 'diameter_um': 20000.0}
        return out

    def hidden_parameters(self) -> dict:
        self.calls.append('hidden_parameters')
        return {k: sorted(v) for k, v in HIDDEN_PARAMETERS[self.level].items()}

    def _set_lens(self, name: str, excitation: float) -> float:
        v = float(np.clip(excitation, *LENS_RANGE))
        if v > self.lens[name]:
            self.lens_dir[name] = 1
        elif v < self.lens[name]:
            self.lens_dir[name] = -1
        self.lens[name] = v
        return v

    def set_lens(self, name: str, excitation: float) -> Any:
        self.calls.append('set_lens')
        return self._ret(self._set_lens(name, excitation))

    def set_deflector(self, name: str, x: float, y: float) -> Any:
        self.calls.append('set_deflector')
        self.deflector[name] = (float(np.clip(x, *DEFLECTOR_RANGE)), float(np.clip(y, *DEFLECTOR_RANGE)))
        return self._ret(self.deflector[name])

    def set_specimen(self, inserted: bool) -> Any:
        self.calls.append('set_specimen')
        self.specimen_in = bool(inserted)
        return self._ret(self.specimen_in)

    def set_ht_offset(self, volts: float) -> Any:
        self.calls.append('set_ht_offset')
        self.ht_offset_V = float(np.clip(volts, *HT_RANGE_V))
        return self._ret(self.ht_offset_V)

    def reset(self) -> Any:
        self.calls.append('reset')
        for n in LENSES:
            self._set_lens(n, 1.0)
        self.deflector = {n: (0.0, 0.0) for n in DEFLECTORS}
        self.specimen_in, self.ht_offset_V = True, 0.0
        return self._ret(None)

    def acquire(self, exposure_s: float = 0.01, binning: int = 8, **extra: Any) -> dict:
        self.calls.append('acquire')
        if extra:
            raise TypeError('unexpected keyword')
        if self._budget is not None and self.acquisitions >= self._budget:
            raise RuntimeError('acquisition budget used up')
        npx = CAMERA_PX // int(binning)
        image = np.zeros((npx, npx), np.uint32)
        c = npx // 2
        r = max(1, int(round(self._spot * (1.0 + 0.1 * (self.lens['projector_lens_2'] - 1.0)))))
        image[c - r:c + r, c - r:c + r] = 50
        self.acquisitions += 1
        electrons = 1e-9 * float(exposure_s) / 1.602176634e-19
        reply = {'image': image, 'pixel_size_m': 14e-6 * int(binning), 'binning': int(binning),
                 'exposure_s': float(exposure_s), 'electrons': electrons, 'beam_current_A': 1e-9,
                 'note': f'synthetic seed={self._seed}'}
        if self.flavor == 'control':
            reply['image'] = np.frombuffer(image.tobytes(), '<u4').reshape(image.shape)     # read-only, as upstream
        return reply
