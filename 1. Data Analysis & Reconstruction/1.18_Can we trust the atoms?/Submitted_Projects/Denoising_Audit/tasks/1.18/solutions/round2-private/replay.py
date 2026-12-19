"""One fixed synthetic seed, one native method, one charged start."""
import argparse
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import panel
import stress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('seed', type=int, choices=(40118100, 40118500, 40118501))
    parser.add_argument('method', choices=('gauss1', 'raw1', 'simple1', 'crystal1'))
    args = parser.parse_args()
    if not __debug__:
        parser.error('Enable assertions')
    if args.method == 'raw1' and args.seed != 40118100:
        parser.error('Only the lead confirmation included raw')
    out = args.output / str(args.seed)
    if args.method == 'gauss1':
        out.mkdir(parents=True, exist_ok=False)
    elif not (out / 'gauss1.json').is_file():
        parser.error('First run gauss1 for the same seed')
    if (out / (args.method + '.json')).exists():
        parser.error('Output already exists')
    generate = stress.generate if args.seed == 40118501 else panel.simulated
    result = panel.run(args.seed, args.method, out, generate)
    print(args.seed, args.method, result['score'], result['summary'][8])


if __name__ == '__main__':
    main()
