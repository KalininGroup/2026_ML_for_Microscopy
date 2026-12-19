#!/usr/bin/env python3
"""Validate the installed IntelliProbe model before running organiser scans."""
# Load the bundled inference modules, independent of the working directory.
import sys as _sys
from pathlib import Path as _Path
_src = str(_Path(__file__).resolve().parent / "src")
if _src not in _sys.path:
    _sys.path.insert(0, _src)

import argparse
import json
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from bundle import read_manifest, load, MANIFEST, use_cumulative
from fusion import Detector
from integrated_detector import BASE_THRESHOLD

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structure-only', action='store_true', help='Verify weight files and checksums without deserialization.')
    p.add_argument('--smoke', action='store_true', help='Run 32 deterministic illustrative height rows; not a validation accuracy test.')
    p.add_argument('--allow-version-mismatch', action='store_true', help='Advanced troubleshooting only. Does not establish prediction parity.')
    a = p.parse_args()
    model_paths = read_manifest(verify=True)
    meta = json.loads(MANIFEST.read_text())
    print(f'Integrity: {len(model_paths)} model files, all SHA-256 checksums correct.')
    print('Packaged policy:', 'cumulative' if use_cumulative() else 'frozen',
          'threshold:', BASE_THRESHOLD)
    if a.structure_only:
        return
    problems = []
    for name, expected in meta['packages'].items():
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            problems.append(f'{name}: expected {expected}; found {actual}')
    if problems:
        print('Environment differs from the recorded inference environment:')
        print('\n'.join(problems))
        if not a.allow_version_mismatch:
            raise SystemExit('Install requirements-frozen.txt in an isolated environment before loading models.')
    with threadpool_limits(limits=1):
        models, native = load(verify=False)
        print('PASS: fitted estimators and CPU texture network load.')
        if a.smoke:
            det = Detector({'pixel_size_nm': 1.0, 'n_lines': 1024, 'n_columns': 1024},
                           models, True, native, cumulative=use_cumulative())
            x = np.linspace(0, 12*np.pi, 1024, dtype=np.float32)
            for i in range(32):
                trace = (0.4*np.sin(x+i*0.06) + 0.1*np.cos(x*3-i*0.07)).astype(np.float32)
                score, q = det.step(i, trace, trace.copy())
                q = np.asarray(q)
                if not (np.isfinite(score) and 0 <= score <= 1 and q.shape == (5,)
                        and np.isfinite(q).all() and np.isclose(q.sum(), 1., atol=1e-4)):
                    raise ValueError(f'Invalid output on illustrative row {i}')
            print('PASS: 32-row causal interface smoke test. No accuracy claim.')

if __name__=='__main__':
    main()
