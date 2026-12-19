"""Measured-only packets, single-image demonstration and grouped local evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'readers'), str(ROOT/'emseek')]
import benchmark
import gates
import compare
import common
import policy
from fixed_readers import Readers, digest
import numpy as np


class Continuous(Readers):
    """Apply the saved per-arm, per-fraction thresholds to independently ranked lists."""

    def __init__(self):
        super().__init__()
        common.pins()
        self.params = policy.prepare(common.pin_params())
        self.name = 'continuous'
        self.meta = dict(rule='continuous', raw_rule='longest strictly passing prefix',
                         threshold_sha256=common.sha(common.SET), calibration='thin-scattering simulations',
                         laboratory_validation=False, list_limits=gates.profiles())

    def _one(self, z, m, fraction, arm):
        start = time.perf_counter()
        ranked, _, _, geom = super()._one(z, m, fraction, arm)
        code = str(len(compare.SPECS[fraction][1]))
        count = policy.take(ranked, 'continuous', self.params[code][arm])
        if count is None:
            raise ArithmeticError('No calibrated ranking')
        return ranked, count, 1000*(time.perf_counter()-start), geom


def group(args):
    # The explicit manifest and preparation path share this same physical reader.
    benchmark.run(args,reader_factory=Continuous)
    for name in ('results.sha256', 'inference.sha256'):
        benchmark.verify(args.out/name)


def new_file(path, extension):
    if path.suffix.lower() != extension:
        raise ValueError('Use a '+extension+' output file')
    if not path.parent.is_dir() or path.exists() or path.is_symlink():
        raise ValueError('Choose a new output file in an existing directory')


def mask(args):
    new_file(args.out, '.npy')
    m = compare.prescribed(args.fraction, args.field_id)
    with args.out.open('xb') as stream:
        np.save(stream, m, allow_pickle=False)
    print(args.fraction+'%', int(m.sum()), 'positions. Boolean array indexed by [y,x].')


def native(z, field_id, requested, library):
    """Run isolated optimized code. A caller must trust their own locally built library."""
    script = ROOT.parent/'optimized/source/read_packet.py'
    with tempfile.TemporaryDirectory(prefix='sparse-packet-') as d:
        inp = Path(d)/'observed.npy'
        out = Path(d)/'predicted.json'
        with inp.open('xb') as f:
            np.save(f, z, allow_pickle=False)
        cmd = [sys.executable, '-IB', str(script), 'packet', '--field-id', str(field_id),
               '--input', str(inp), '--out', str(out), '--arm', requested, '--library', str(library)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode:
            raise ValueError('Native verification failed. Use a fresh trusted local build. '+proc.stderr[-200:])
        report = json.loads(out.read_bytes())
        if report['backend']!='native' or report['positions']!=209715:
            raise RuntimeError('Unexpected native report')
        answer = report['outputs']
        for r in answer.values():
            if r['status']=='issued':
                r['flags'] = r['calls']['continuous']
        return answer


def packet(args):
    new_file(args.out, '.json')
    if args.library and args.fraction!='20':
        raise ValueError('The optional compiled backend requires 20% support')
    m = compare.prescribed(args.fraction,args.field_id)
    z = compare.packet(args.input,m)
    if z.shape!=(1024,1024) or z.dtype!=np.float32 or not np.array_equal(np.isfinite(z),m):
        raise ValueError('Expected the exact prescribed observation mask')
    if not np.isnan(z[~m]).all():
        raise ValueError('Unsampled values must be NaN')
    before = digest(z[m].tobytes())
    if args.library:
        readings = native(z, args.field_id, args.arm, args.library)
    else:
        readings = Continuous().pair(z,m,args.fraction,False,requested=args.arm)
    if before!=digest(z[m].tobytes()):
        raise ArithmeticError('Measured data changed')
    expected = {'direct','completed'} if args.arm=='both' else {args.arm}
    if set(readings)!=expected:
        raise RuntimeError('Unexpected reader set')
    limits=gates.profiles([args.fraction],expected,native=bool(args.library))[args.fraction]
    result = {}
    for a,v in readings.items():
        if v['status']=='withheld':
            result[a] = dict(status='withheld', reason=v['reason'], count=None, sites=[])
        elif v['status']=='issued':
            count=v['flags']
            ranked=np.asarray(v['ranked'],float)
            if (ranked.shape!=(150,3) or not np.isfinite(ranked).all()
                    or np.any(np.diff(ranked[:,2])>0) or not 0<=count<=150):
                raise ArithmeticError('Invalid ranking returned')
            rows=[dict(x_px=x, y_px=y, score=s) for x,y,s in ranked[:count].tolist()]
            result[a]=dict(status='issued', count=count, sites=rows, fallback=bool(v.get('fallback',False)))
        else:
            raise RuntimeError('Invalid reader status')
    for arm,readout in result.items():
        readout['list_limit']=limits[arm]
        if readout['count']==1 and not limits[arm]['rank1_endpoint_possible']:
            raise ArithmeticError('Unexpected one-site report from a blocked gate')
    out = dict(schema='sparse-stem-list-v1', field_id=args.field_id, percent=float(args.fraction),
               measured_positions=int(m.sum()),support_sha256=digest(m.tobytes()), observed_sha256=before,
               coordinates='zero-based pixel edges; [row=0,column=0] has center x=0.5, y=0.5',
               rule='continuous',backend='native' if args.library else 'reference',
               diagnostic_only=True,calibration='synthetic thin-scattering model', outputs=result)
    with args.out.open('x',encoding='utf-8') as stream:
        json.dump(out, stream,allow_nan=False,indent=2)
    for a,r in result.items():
        print(a, r['status'], r.get('reason') if r['count'] is None else str(r['count'])+' candidate sites')
        if not r['list_limit']['rank1_endpoint_possible']:
            print('Warning.',r['list_limit']['explanation'])
    print('Diagnostic only. An empty list does not establish an intact field.')
