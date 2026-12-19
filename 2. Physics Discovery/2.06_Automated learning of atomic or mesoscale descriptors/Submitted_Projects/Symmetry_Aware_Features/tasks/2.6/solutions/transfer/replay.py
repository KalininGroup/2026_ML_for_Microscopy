"""Usage: python3 -B replay.py A /absolute/new/output [method ...]"""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'
os.environ.update(UV_OFFLINE='1', PIP_NO_INDEX='1', CUDA_VISIBLE_DEVICES='')
import datetime, hashlib, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
import scipy, sklearn
from fixtures import generate, START
from benchmark import benchmark, METHODS
from audit import audit
from check import check


def main():
    panel, out, *methods = sys.argv[1:]
    root = Path(__file__).resolve().parent
    dest = Path(out)
    assert dest.is_absolute() and panel in START
    methods = methods or (METHODS[:6] if panel == 'C' else METHODS)
    assert set(methods) <= set(METHODS + ['test'])
    if panel == 'C':
        assert len(methods) <= 6 and set(methods) <= set(METHODS[:6])
    dest.mkdir(mode=0o700)
    def log(**row):
        row.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), panel=panel)
        with (dest/'ledger.jsonl').open('a') as f:
            print(json.dumps(row), file=f, flush=True)
            os.fsync(f.fileno())
        print(json.dumps(row), flush=True)

    log(event='setup', host=platform.node(), pid=os.getpid(), argv=sys.argv, python=platform.python_version(),
        libraries=[np.__version__, scipy.__version__, sklearn.__version__],
        hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.glob('*.py')})
    for i, method in enumerate(methods, 1):
        log(event='charged', index=i, method=method)
    start = time.monotonic()
    fields = generate(dest, panel) if set(methods) != {'test'} else {}
    log(event='generated', seconds=time.monotonic()-start, **fields)
    for i, method in enumerate(methods, 1):
        start = time.monotonic()
        rc, errors = 1, {}
        try:
            if method == 'test':
                result = check()
            else:
                result = benchmark(dest, panel, fields['data'], method)
                result['counts'] = audit(result)
                errors = {p:v['errors'] for p,v in result['counts'].items()}
            with (dest/f'{i:02d}-{method}.json').open('x') as out:
                json.dump(result, out, allow_nan=False)
            rc = 0
        finally:
            log(event='finish', index=i, method=method, seconds=time.monotonic()-start,
                rss_linux_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, exit=rc, errors=errors)


if __name__ == '__main__':
    main()
