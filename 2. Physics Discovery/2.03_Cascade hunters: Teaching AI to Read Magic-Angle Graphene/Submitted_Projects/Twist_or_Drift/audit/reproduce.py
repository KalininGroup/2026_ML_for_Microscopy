"""Reproduce the 86 x 4 x 3 independently designed validation using the locked CLI."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_freeze(freeze):
    spec = json.loads(freeze.read_text())
    for name, signature in spec.get('v1.1', spec)['sha256'].items():
        if digest(PROJECT / name) != signature:
            raise RuntimeError(f'Check {name} against the supplied freeze before running.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New directory for all generated evidence')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--confirm', action='store_true', help='Use the new confirmation seed')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Choose at least one worker')
    if 'CASCADE_HUNTERS_DATA' not in os.environ:
        parser.error('Point CASCADE_HUNTERS_DATA at the challenge dataset as in the main README.')
    data = Path(os.environ['CASCADE_HUNTERS_DATA']).expanduser().resolve()
    if not (data / 'theory' / 'ipt' / 'index.csv').is_file():
        parser.error('Missing IPT theory. See the main README.')
    verify_freeze(PROJECT / 'FREEZE.json')
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', CASCADE_HUNTERS_DATA=str(data))

    def run(script, *arguments, source=data):
        subprocess.run([sys.executable, str(script), *map(str, arguments)],
                       check=True, cwd=PROJECT, env=dict(env, CASCADE_HUNTERS_DATA=str(source)))

    # Generate blind inputs and keep the labels in the evaluation folder only.
    run(HERE / 'generate_audit.py', out, *(['--confirm'] if args.confirm else []))
    view = out / 'public'
    # Copy only what both predictors use. The original data directory is untouched.
    shutil.copytree(data / 'theory' / 'ipt', view / 'theory' / 'ipt')
    run(HERE / 'baseline_audit.py', out / 'baseline.csv', source=view)
    # Use the frozen prediction code unchanged. The local split alias uses only synthetic IDs.
    (view / 'pseudo' / 'audit').rename(view / 'pseudo' / 'test')
    run(PROJECT / 'scripts' / 'fit_split.py', '--split', 'test', '--workers', args.workers,
        '--out', out / 'fit.json', source=view)
    run(PROJECT / 'scripts' / 'predict.py', '--fits', out / 'fit.json', '--split', 'test',
        '--out', out / 'proposed.csv', source=view)
    run(HERE / 'compare_predictions.py', out / 'truth.csv', out / 'baseline.csv',
        out / 'proposed.csv', out / 'audit.json')
    actual = json.loads((out / 'audit.json').read_text())
    expected = HERE / ('confirm.json' if args.confirm else 'audit.json')
    if expected.exists() and actual != json.loads(expected.read_text()):
        raise RuntimeError('Metrics differ from the reference run. Preserve this output for inspection.')
    print('Audit complete', digest(out / 'proposed.csv'))

if __name__ == '__main__':
    main()
