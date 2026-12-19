#!/usr/bin/env python3
"""Challenge 2.4: run a column policy on a native organiser backend and write a ``score.py`` submission JSON.

Run a policy (``module:callable``, default the L1 ``gauss_newton_active_a_optimal`` arm) and write one file:

    python scripts/submit_column_2_4.py --level L1 --backend option_a --seed 1234 --allow-practice-seed \\
        --allow-protected-seed --team "Z2 Probe" --out submission.json
    python scripts/submit_column_2_4.py --level L1 --backend client --url http://127.0.0.1:8790 --team "Z2 Probe" \\
        --allow-practice-seed --out submission.json
    python scripts/submit_column_2_4.py --level L2 --backend mock --seed 77 --team demo \\
        --policy mic_agent.column_submission_adapter:nominal_prior_baseline --out /tmp/demo.json

Check a file offline against the L1 / L2 / L3 schema (no backend is opened):

    python scripts/submit_column_2_4.py --verify-only submission.json [--level L2]

Opening a real column (``oracle``, ``option_a``, or a ``client`` server on any seed) needs
``--allow-practice-seed`` (and ``--allow-protected-seed`` for IDs >= 1000). The adapter never calls ``truth()``.
Identifiability labels are always derived from the reported ``sigma / prior_scale``; the policy's own labels are
only compared (``label_disagreements``). The client timeout must be >= 300 s (no bypass). Output names only the
file's base name; only this adapter's own fixed messages are printed, anything else by exception type only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))

from mic_agent.column_submission_adapter import (  # noqa: E402
    BACKENDS,
    DEFAULT_MAX_STEPS,
    IDENTIFIABILITY_LABELS,
    MIN_CLIENT_TIMEOUT_S,
    AdapterConfigError,
    NativeAdapterError,
    NativeColumnPolicyEnv,
    SeedGuardError,
    SubmissionValidationError,
    TimeMarginReached,
    build_submission_payload,
    count_label_disagreements,
    load_policy_entrypoint,
    open_native_backend,
    run_native_policy,
    validate_submission_payload,
    write_submission_json,
)

DEFAULT_POLICY = 'mic_agent.policies.column_inversion:gauss_newton_active_a_optimal'
# Policy modules whose entrypoints model only some levels; running them elsewhere would spend images for nothing.
LEVEL_LIMITED_MODULES = {'mic_agent.policies.column_inversion': ('L1',)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--verify-only', type=Path, metavar='SUBMISSION_JSON',
                    help='Validate an existing submission file offline and exit.')
    ap.add_argument('--level', choices=('L1', 'L2', 'L3'))
    ap.add_argument('--backend', choices=BACKENDS)
    ap.add_argument('--seed', type=int, help='Column ID (required except for a client server that reports one).')
    ap.add_argument('--team', help='Team name written into the submission.')
    ap.add_argument('--policy', default=DEFAULT_POLICY, help="Policy entrypoint 'module:callable'.")
    ap.add_argument('--out', type=Path, help='Submission JSON to write (atomically).')
    ap.add_argument('--calibration-factor', type=float, default=1.0,
                    help='Frozen c_cal >= 1: exported sigma = c_cal * s_raw; labels use reported sigma.')
    ap.add_argument('--max-acquisitions', '--budget', type=float, default=None, help='Cap below the backend budget (<= 3000).')
    ap.add_argument('--max-steps', type=int, default=DEFAULT_MAX_STEPS)
    ap.add_argument('--out-of-range', choices=('reject', 'clip'), default='reject',
                    help='Policy commands outside the ranges: reject (evaluator parity) or clip (oracle behaviour).')
    ap.add_argument('--allow-practice-seed', action='store_true',
                    help='Explicitly allow opening a real column for this seed (rule B-1).')
    ap.add_argument('--allow-protected-seed', action='store_true', help='Also allow column IDs >= 1000.')
    ap.add_argument('--allow-level-mismatch', action='store_true',
                    help='Run a policy module on a level it does not declare support for.')
    ap.add_argument('--url', default='http://127.0.0.1:8790', help='Column server URL (client backend).')
    ap.add_argument('--client-timeout', type=float, default=600.0,
                    help=f'HTTP timeout in s (>= {MIN_CLIENT_TIMEOUT_S:.0f} required).')
    ap.add_argument('--prefer', choices=('edmore', 'harness'), default='edmore',
                    help='option_a: EDMORE TEM twin (falls back to in-process) or force the in-process harness.')
    ap.add_argument('--twin-host', default='127.0.0.1')
    ap.add_argument('--twin-port', type=int, default=7524)
    ap.add_argument('--mock-flavor', choices=('oracle', 'client', 'control'), default='oracle')
    return ap.parse_args(argv)


def _counts(labels: dict[str, str]) -> dict[str, int]:
    return {k: sum(v == k for v in labels.values()) for k in IDENTIFIABILITY_LABELS}


def verify_only(path: Path, level: str | None) -> int:
    ok = True
    try:
        payload = json.loads(path.read_text(encoding='utf8'))
    except Exception:
        ok = False
    if not ok:
        print(f'verify: cannot read JSON from {path.name}', file=sys.stderr)
        return 2
    try:
        checked = validate_submission_payload(payload, level=level)
    except SubmissionValidationError as exc:
        print(f'verify: {path.name} INVALID', file=sys.stderr)
        for problem in exc.problems:
            print(f'  - {problem}', file=sys.stderr)
        return 1
    n = sum(len(v) for v in checked['estimates'].values())
    print(f'verify: {path.name} OK  level={checked["level"]} parameters={n} acquisitions={checked["acquisitions"]} '
          f'identifiability={_counts(checked["identifiability"])}')
    return 0


def run(args: argparse.Namespace) -> int:
    missing = [flag for flag, value in (('--level', args.level), ('--backend', args.backend), ('--team', args.team),
                                        ('--out', args.out)) if not value]
    if missing:
        print(f'missing required option(s): {", ".join(missing)}', file=sys.stderr)
        return 2
    if not args.team.strip():
        print('refused: --team must not be blank', file=sys.stderr)
        return 2
    if not (math.isfinite(args.calibration_factor) and args.calibration_factor >= 1.0):
        print('refused: --calibration-factor must be a finite number >= 1.0', file=sys.stderr)
        return 2
    module = args.policy.split(':', 1)[0]
    supported = LEVEL_LIMITED_MODULES.get(module)
    if supported and args.level not in supported and not args.allow_level_mismatch:
        print(f'policy module supports {"/".join(supported)} only; refusing {args.level} '
              '(use --allow-level-mismatch to override)', file=sys.stderr)
        return 2
    problems = refused = failed = None
    try:
        policy_fn = load_policy_entrypoint(args.policy)
        backend = open_native_backend(
            args.backend, args.level, args.seed, url=args.url, timeout_s=args.client_timeout, prefer=args.prefer,
            twin_host=args.twin_host, twin_port=args.twin_port, allow_practice_seed=args.allow_practice_seed,
            allow_protected_seed=args.allow_protected_seed, mock_flavor=args.mock_flavor)
        env = NativeColumnPolicyEnv(backend.col, args.level, seed=backend.seed, max_acquisitions=args.max_acquisitions,
                                    max_steps=args.max_steps, out_of_range=args.out_of_range)
        result = run_native_policy(policy_fn, env)
        payload = build_submission_payload(args.level, result.estimates, team=args.team, seed=backend.seed,
                                           acquisitions=result.budget_used, images=result.acquisitions,
                                           seconds=result.timings['wall_s'], c_cal=args.calibration_factor)
        disagreements = count_label_disagreements(result.policy_report.get('ref_identifiability'),
                                                  payload['identifiability'])
        out = write_submission_json(payload, args.out)
    except SubmissionValidationError as exc:      # problem texts are fixed and sanitised by the adapter
        problems = exc.problems
    except TimeMarginReached:
        refused = 'time safety margin reached before policy returned'
    except (SeedGuardError, NativeAdapterError, AdapterConfigError) as exc:   # this adapter's own fixed messages
        refused = str(exc)
    except Exception as exc:                      # backend / policy internals: type only, no paths or values
        failed = type(exc).__name__
    if problems is not None:
        print('submission refused (no file written):', file=sys.stderr)
        for problem in problems[:40]:
            print(f'  - {problem}', file=sys.stderr)
        return 1
    if refused is not None:
        print(f'refused: {refused}', file=sys.stderr)
        return 2
    if failed is not None:
        print(f'run failed: {failed}', file=sys.stderr)
        return 3
    for warning in backend.warnings + result.warnings:
        print(f'warning: {warning}', file=sys.stderr)
    print(f'submission written: {out.name}  level={payload["level"]} backend={backend.kind} '
          f'acquisitions={payload["acquisitions"]} steps={result.steps} rejected={result.rejected_calls} '
          f'c_cal={args.calibration_factor:g} identifiability={_counts(payload["identifiability"])} '
          f'label_disagreements={disagreements}')
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_only is not None:
        return verify_only(args.verify_only, args.level)
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
