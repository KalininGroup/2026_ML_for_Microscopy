"""Offline replay of frozen methods on pinned public measurements."""
import argparse
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import json
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'UV_OFFLINE', 'PIP_NO_INDEX'):
    os.environ[key] = '1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('experimental', type=Path, help='Flat folder of three NPZs or experiment directory')
    parser.add_argument('output', type=Path, help='Fresh directory')
    parser.add_argument('--mode', choices=['full', 'fixed', 'real', 'all'], default='all')
    parser.add_argument('--reverse', action='store_true')
    a = parser.parse_args()
    if not __debug__:
        parser.error('Assertions must be enabled')
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.mode == 'all':
        for mode in ('fixed', 'full', 'real'):
            subprocess.run([sys.executable, '-Bs', str(Path(__file__).resolve()), str(a.data),
                            str(a.experimental), str(out / mode), '--mode', mode]
                           + (['--reverse'] if a.reverse else []), check=True)
        return
    start = time.monotonic()
    if a.mode == 'real':
        os.environ['MPLCONFIGDIR'] = str(out / 'mpl')
        import real
        real.run(a.data.resolve(), a.experimental.resolve(), out)
    else:
        import public
        public.run(a.data.resolve(), out, a.mode, a.reverse)
    import numpy, scipy
    usages = [resource.getrusage(k) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    cost = dict(mode=a.mode, reverse=a.reverse, elapsed_s=time.monotonic()-start,
                cpu_s=sum(r.ru_utime+r.ru_stime for r in usages),
                max_process_KiB=max(r.ru_maxrss for r in usages)/(1024 if sys.platform == 'darwin' else 1),
                python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__)
    (out / 'cost.json').write_text(json.dumps(cost, indent=2))
    print(cost, flush=True)


if __name__ == '__main__':
    main()
