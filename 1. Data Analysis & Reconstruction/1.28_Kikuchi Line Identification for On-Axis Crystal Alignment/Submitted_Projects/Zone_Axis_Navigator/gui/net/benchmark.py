"""Measure the studio's accuracy on the notebook's simulated test patterns (needs Node.js).

    python gui/net/benchmark.py [test_patterns.npz]       (default: the file named in gui/sources.json)

Uses the master pattern and network currently in gui/data.js and gui/netw.js, so run gui/build.py first.
The test file holds, per crystal, the patterns ("GaAs", "AlGaAs") and their true tilts ("tilt_GaAs", "tilt_AlGaAs",
degrees, camera frame) and the camera rotation "phi" (radians), as in the notebook's section 6.
"""
import json, math, os, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GUI = os.path.normpath(os.path.join(HERE, '..'))
ROOT = os.path.normpath(os.path.join(GUI, '..'))

if __name__ == '__main__':
    src = json.load(open(os.path.join(GUI, 'sources.json'), encoding='utf-8'))
    npz = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, src['test_patterns'])
    z = np.load(npz, allow_pickle=False); mats = [k for k in z.files if f'tilt_{k}' in z.files]
    if not mats: raise SystemExit(f'{npz}: expected arrays like "GaAs" with "tilt_GaAs"; it holds {z.files}')
    P = np.concatenate([z[m].astype(np.float32) for m in mats]); T = np.concatenate([z[f'tilt_{m}'] for m in mats])
    tmp = tempfile.mkdtemp(prefix='kikuchi_bench_')
    try:
        P.tofile(os.path.join(tmp, 'test.f32'))
        json.dump(dict(n=len(P), s=P.shape[1], t=T.tolist(), mat=sum(([m] * len(z[m]) for m in mats), []),
                       counts=', '.join(f'{len(z[m])} {m}' for m in mats),
                       phi=math.degrees(float(z['phi'])) if 'phi' in z.files else src['instrument']['phi'],
                       scale=src['instrument']['scale'], probe=src['instrument']['probe']), open(os.path.join(tmp, 'test.json'), 'w'))
        node = shutil.which('node')
        if not node: raise SystemExit('Node.js is needed for the benchmark (https://nodejs.org)')
        sys.exit(subprocess.call([node, os.path.join(HERE, 'benchmark.js'), GUI, tmp]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
