"""Run a fresh 1.18 study without writing to the archived results.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import argparse
from pathlib import Path
import subprocess
import sys

def plan(base, with_wei=False, sources=None, prepared=None):
    data = prepared if prepared is not None else base / 'data'
    out, extra = base / 'out', base / 'extra'
    datasets = ['experimental', 'ladder']
    if prepared is None:
        for kind in datasets:
            cmd = ['reproduce.py', 'prepare', kind, '--data', data]
            if sources is not None:
                name = {'experimental':'experimental_test_set.pkl',
                        'ladder':'simulated_SSIM_test_set.pkl'}[kind]
                cmd.extend(['--source', sources / name])
            yield cmd
    yield ['reproduce.py', 'check', '--data', data]
    stages = ['pilot', 'test', 'experimental']
    for task in stages + ['pairs']:
        yield ['reproduce.py', task, '--data', data, '--out', out]
    if with_wei:
        if prepared is None:
            dest = data / 'raw' / 'wei_atom.h5'
            if sources is not None:
                yield ['-m', 'tools.workflow', '--copy-wei', sources / dest.name, dest]
            else:
                yield ['-m', 'tools.get_wei', '--dest', dest]
            yield ['reproduce.py', 'prepare', 'wei', '--source', dest, '--data', data]
        yield ['-m','supplement.check_wei','--data',data,'--extra',extra]
        yield ['reproduce.py', 'wei', '--data', data, '--out', out]
        stages.append('wei')
    yield ['-m', 'tools.audit', '--results', out, '--stages', *stages, '--export']
    for stage in stages:
        yield ['-m', 'supplement.point_uncertainty', out / stage, extra / stage]
        yield ['-m', 'supplement.diagnostics', stage, '--data', data, '--results', out, '--extra', extra]
        if stage != 'pilot':
            yield ['-m', 'supplement.contrast', stage, '--data', data, '--results', out, '--extra', extra]
    yield ['-m', 'supplement.screen', '--data', data, '--results', out, '--extra', extra]
    yield ['-m', 'review.build', '--data', data, '--results', out, '--extra', extra,
           '--output', base / 'review.html'] + ([] if with_wei else ['--without-wei'])
    yield ['-m', 'tools.compare', out, '--stages', *stages, '--save', base / 'comparison.json']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('reproduction/full'))
    parser.add_argument('--with-wei', action='store_true', help='Run the separate, slow real-image check.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--sources', type=Path, help='Directory containing the original, pinned .pkl and optional .h5 files.')
    group.add_argument('--prepared', type=Path, help='Reuse the previously prepared data tree, including raw/wei_atom.h5 if applicable.')
    parser.add_argument('--plan', action='store_true', help='Print commands and exit before any download or computation.')
    parser.add_argument('--copy-wei', type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.copy_wei:
        from tools.get_wei import verified
        import shutil
        source, dest = args.copy_wei
        verified(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as f, dest.open('xb') as g:
            shutil.copyfileobj(f, g)
        verified(dest)
        return
    if not __debug__:
        parser.error('Turn off Python -O to enable verification.')
    if not args.plan and args.root.exists():
        parser.error('Choose an unused --root. To resume, run the remaining commands from --plan individually.')
    if Path.cwd().resolve() != Path(__file__).resolve().parents[1]:
        parser.error('Run python -m tools.workflow from the repository root.')
    for line in plan(args.root, args.with_wei, args.sources, args.prepared):
        command = [sys.executable, '-B', '-X', 'utf8', *map(str, line)]
        print(subprocess.list2cmdline(command), flush=True)
        if not args.plan:
            subprocess.run(command, check=True)

if __name__ == '__main__':
    main()
