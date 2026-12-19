"""Organiser entrypoint for Titan column challenge 2.4.

Run with --level L1 --seed ID --url http://127.0.0.1:8790 --out FILE --team NAME.
Use --local for in-process practice. A policy is a callable taking the restricted
policy facade and returning nested raw [value, sigma] pairs. L1, L2, and L3 use
calibrated arms; L3 defaults to nominal estimates without a column_l3 plugin.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

DEFAULT_BUDGET = 3000.0
MIN_CLIENT_TIMEOUT_S = 300.0
CALIBRATION_FILE = ROOT / 'src' / 'mic_agent' / 'column_calibration_locked.json'
CONNECT_RETRY_S = 15.0
DEFAULT_ARM = 'gauss_newton_static_fisher_order'
DEFAULT_ARM_L2 = 'l2_rk4_static_fisher'
DEFAULT_ARM_L3 = 'l3_rk4_fixed_sweep'
MARGIN_S = 120.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--level', required=True, choices=('L1', 'L2', 'L3'))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--url', default='http://127.0.0.1:8790')
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--team', default='team name')
    parser.add_argument('--budget', type=float, default=DEFAULT_BUDGET)
    parser.add_argument('--time-limit', type=float, default=5400.0)
    parser.add_argument('--client-timeout', type=float, default=600.0)
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument('--calibration-factor', type=float, help='Check the expected locked factor')
    calibration.add_argument('--calibration-file', type=Path,
                             help='Level to c_cal JSON map, default src/mic_agent/column_calibration_locked.json')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--arm', help='Policy function in column_inversion (L1), column_l2_rk4 (L2), or column_l3 (L3)')
    group.add_argument('--policy', help='module:callable for the requested level')
    return parser.parse_args(argv)


def _policy(args):
    from mic_agent.column_submission_adapter import load_policy_entrypoint, nominal_prior_baseline

    if args.policy:
        return load_policy_entrypoint(args.policy)
    if args.level == 'L1':
        return load_policy_entrypoint(f'mic_agent.policies.column_inversion:{args.arm or DEFAULT_ARM}')
    if args.level == 'L2':
        return load_policy_entrypoint(f'mic_agent.policies.column_l2_rk4:{args.arm or DEFAULT_ARM_L2}')
    module = 'mic_agent.policies.column_l3'
    try:
        return load_policy_entrypoint(f'{module}:{args.arm or DEFAULT_ARM_L3}')
    except ModuleNotFoundError as exc:
        if exc.name != module or args.arm is not None:
            raise
    print('No level policy installed. Using nominal estimates.', file=sys.stderr)
    return nominal_prior_baseline


def _find_packages():
    """Discover organiser packages from both the checkout and launch directory."""
    cwd = Path.cwd()
    roots = [*Path(__file__).resolve().parents, cwd, *cwd.parents]
    if os.environ.get('EDMORE'):
        roots.append(Path(os.environ['EDMORE']).resolve())
    for root in dict.fromkeys(roots):
        for base, package in ((root, 'mlm3/column_oracle'), (root / 'vendor/talos-twin', 'tem_twin3')):
            if (base / package).is_dir() and str(base) not in sys.path:
                sys.path.append(str(base))


def _checked_factor(value):
    if type(value) not in (float, int) or not 1 <= value < math.inf:
        raise ValueError('invalid locked calibration')
    return float(value)


_POLICY_MODULES_BY_LEVEL = {
    'L1': 'mic_agent.policies.column_inversion',
    'L2': 'mic_agent.policies.column_l2_rk4',
    'L3': 'mic_agent.policies.column_l3',
}
_POLICY_ARM_ALIASES = {
    ('mic_agent.policies.column_l2_rk4', 'solve'): 'l2_rk4_static_fisher',
    ('mic_agent.policies.column_l3', 'solve'): 'l3_rk4_static_fisher',
}


def _policy_arm_name(level, policy):
    if policy is None:
        return None
    mod = getattr(policy, '__module__', '')
    name = getattr(policy, '__name__', '')
    if mod != _POLICY_MODULES_BY_LEVEL.get(level):
        return None
    return _POLICY_ARM_ALIASES.get((mod, name), name)


def _calibration(args, policy=None):
    from mic_agent.column_submission_adapter import nominal_prior_baseline

    path = args.calibration_file or CALIBRATION_FILE
    table = json.loads(path.read_text(encoding='utf8'))
    levels = table.get('calibration_c', table.get('c_cal', table))
    nominal_only = table.get('uncalibrated_nominal_only_levels', [])
    if policy is nominal_prior_baseline:
        if args.level in levels:
            _checked_factor(levels[args.level])
            factor = 1.0
        elif args.level == 'L3' and isinstance(nominal_only, list) and args.level in nominal_only:
            factor = 1.0
        else:
            raise KeyError(args.level)
    else:
        factor = _checked_factor(levels[args.level])
        arm_table = table.get(f'calibration_c_by_arm_{args.level}')
        if args.level in ('L1', 'L2', 'L3') and args.arm is not None:
            factor = _checked_factor(table[f'calibration_c_by_arm_{args.level}'][args.arm])
        else:
            arm_name = _policy_arm_name(args.level, policy)
            if arm_name is not None and isinstance(arm_table, dict):
                factor = _checked_factor(arm_table[arm_name])
    if args.calibration_factor is not None and _checked_factor(args.calibration_factor) != factor:
        raise ValueError('calibration factor differs from lock')
    return factor


def _nominal(level):
    """Stdlib-only snapshot of public column_instrument priors, checked for parity in tests."""
    lenses = [('c1_lens', 537.8, 8.), ('c2_lens', 634.5, 8.), ('c3_lens', 734.9, 8.),
              ('mini_condenser', 870.9, 2.5), ('objective_lens', 900., 2.), ('diffraction_lens', 1061.3, 5.),
              ('intermediate_lens', 1154.2, 5.), ('projector_lens_1', 1200., 5.), ('projector_lens_2', 1277.3, 5.)]
    deflectors = [('gun_deflector', 337.7), ('beam_deflector_upper', 814.8), ('beam_deflector_lower', 842.3),
                  ('image_deflector_upper', 950.4), ('image_deflector_lower', 993.3)]
    first_lens, first_deflector = {'L1': (5, 3), 'L2': (2, 1), 'L3': (0, 0)}[level]
    estimates = {}
    for name, z, width in lenses[first_lens:]:
        estimates[name] = {'z_mm': [z, 2.0], 'half_width_mm': [width, width * 0.15], 'gain': [1.0, 0.05]}
        if level == 'L3':
            estimates[name]['hysteresis'] = [0.0, 0.002]
    for name, z in deflectors[first_deflector:]:
        estimates[name] = {'z_mm': [z, 2.0], 'gain_mT_per_unit': [0.1, 0.1 * 0.1], 'rotation_deg': [0.0, 5.0]}
    if level == 'L3':
        estimates['c2_aperture'] = {'z_mm': [656.94, 2.0]}
    return estimates


def _write_initial(args, out, estimates):
    """Leave a scoreable file even if NumPy or the policy cannot import."""
    labels = {f'{el}.{p}': 'not' for el, group in estimates.items() for p in group}
    payload = dict(team=args.team.strip(), level=args.level, seed=args.seed, acquisitions=0.0,
                   images=0, seconds=0.0, estimates=estimates, identifiability=labels)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=out.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as tmp:
            json.dump(payload, tmp, indent=1, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, out)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def _open(args, deadline):
    from mic_agent.column_submission_adapter import NativeConnectionRefused, open_native_backend

    stop = min(time.monotonic() + CONNECT_RETRY_S, deadline - MARGIN_S)
    delay = 0.25
    remaining_backoff = CONNECT_RETRY_S
    while True:
        try:
            return open_native_backend(
                'oracle' if args.local else 'client', args.level, args.seed, url=args.url,
                timeout_s=args.client_timeout, allow_practice_seed=True, allow_protected_seed=True)
        except (NativeConnectionRefused, ConnectionRefusedError):
            if args.local or delay > remaining_backoff or time.monotonic() + delay > stop:
                raise
            time.sleep(delay)
            remaining_backoff -= delay
            delay = min(2.0, delay * 2)


def main(argv=None):
    args = parse_args(argv)
    if (args.seed < 0 or not args.team.strip() or not 0 < args.budget <= DEFAULT_BUDGET
            or not 0 < args.time_limit < math.inf or not MIN_CLIENT_TIMEOUT_S <= args.client_timeout < math.inf):
        print('Invalid submission options.', file=sys.stderr)
        return 2
    out = args.out or Path(f'{args.level}_{args.seed}.json')
    start = time.monotonic()
    fallback = _nominal(args.level)
    try:
        _write_initial(args, out, fallback)
    except (OSError, ValueError, OverflowError):
        print('Could not write initial submission.', file=sys.stderr)
        return 1
    try:
        from mic_agent.column_submission_adapter import (
            NativeColumnPolicyEnv, _parse_url, build_submission_payload,
            run_native_policy, write_submission_json,
        )
    except Exception:
        print('Could not import column adapter. Nominal submission retained.', file=sys.stderr)
        return 1
    try:
        _parse_url(args.url)
    except (ValueError, TypeError, ImportError):
        print('Invalid server URL.', file=sys.stderr)
        return 2
    # Resolve explicit --policy (any level) and default L3 plugin discovery before
    # validating the lock so calibration binds strictly to that exact callable.
    try:
        policy = _policy(args) if (args.policy is not None or (args.level == 'L3' and args.arm is None)) else None
    except Exception:
        print('Could not load level policy. Nominal submission retained.', file=sys.stderr)
        return 1
    try:
        factor = _calibration(args, policy)
    except (ImportError, ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError, RecursionError):
        print(f'Missing or invalid locked calibration for {args.level}.', file=sys.stderr)
        return 2

    def save(estimates, acquisitions=0.0, images=0, calibration=1.0, repairs=None):
        payload = build_submission_payload(
            args.level, estimates, team=args.team, seed=args.seed, acquisitions=acquisitions,
            images=images, seconds=time.monotonic() - start, c_cal=calibration, repairs=repairs)
        write_submission_json(payload, out)

    env = None
    try:
        if args.time_limit <= MARGIN_S:
            return 0
        _find_packages()
        backend = _open(args, start + args.time_limit)
        env = NativeColumnPolicyEnv(backend.col, args.level, seed=args.seed, max_acquisitions=args.budget,
                                    deadline=start + args.time_limit, safety_margin=MARGIN_S)
        if env.time_left() <= MARGIN_S:
            return 0
        if policy is None:
            policy = _policy(args)
        result = run_native_policy(policy, env)
        repairs = []
        save(result.estimates, result.budget_used, result.acquisitions, factor, repairs)
    except Exception:
        # Retain only the public baseline on failure. Charges are reserved before
        # each request, so a transport timeout can conservatively count one extra.
        if env is not None:
            try:
                save(fallback, env.budget_used, env.acquisitions_used)
            except Exception:
                print('Could not refresh nominal submission.', file=sys.stderr)
                return 1
            if env.time_exhausted:
                print('Time margin reached. Nominal submission retained.', file=sys.stderr)
                return 0
        print('Run stopped. Nominal submission retained.', file=sys.stderr)
        return 1
    if repairs:
        print(f'Repaired parameters: {len(repairs)}', file=sys.stderr)
    for warning in result.warnings:
        print(f'warning: {warning}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
