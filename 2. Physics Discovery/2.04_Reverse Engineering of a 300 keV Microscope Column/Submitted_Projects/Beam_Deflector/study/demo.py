#!/usr/bin/env python3
"""Deterministic offline L3 numerical check. No camera, credentials, connection or solver CLI."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RC = ROOT
LEGACY = RC / 'legacy'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def no_network(event, args):
    if event.startswith('socket.'):
        raise RuntimeError('Network disabled in this offline demonstration.')


def verify_files():
    manifest = ROOT/'software.sha256'
    for line in manifest.read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        path = ROOT/name
        require(path.resolve().is_relative_to(ROOT) and not path.is_symlink()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                'Package file missing or changed: '+name)


def infer(rows):
    """Use the unmodified L3 numerical stages. No server wrapper or request metadata."""
    import acquire3
    import common
    import design_policy
    import correction
    import guarded

    design = acquire3.schedule()
    require(len(rows)==102 and [r['control'] for r in rows]==design, 'Unexpected measurement sequence.')
    solutions, diagnostics = design_policy.solve(rows, {'joint'})
    status = diagnostics['joint']
    for block in ('source', 'gun', 'downstream'):
        require(status.get(block)=='ok', 'Numerical stage failed: '+block)
    # In this internal record only, the correction expects an observation count.
    # It is never emitted as a billed acquisition total.
    doc = design_policy.calibrated(dict(estimates=solutions['joint'], identifiability={}, acquisitions=len(rows)))
    variants, report = correction.corrected(doc, rows)
    require('exception' not in report, 'The optional source calibration declined this numerical example.')
    baseline = variants['blend']
    revised = guarded.promoted(baseline, rows, design)
    keys = {(e, k) for e, fields in common.PUBLIC.items() for k in fields}
    require(len(keys)==52 and keys=={(e,k) for e,r in revised.items() for k in r},
            'Expected all 52 properties.')
    require(all(revised[e][k]==baseline['estimates'][e][k] for e,k in keys if e!='gun_deflector'),
            'Unexpected change in a non-gun property.')
    return baseline['estimates'], revised


def grade(estimate, reference=None):
    import common
    from score import score, prior_sigma

    labels = {}
    for element, row in estimate.items():
        for key, (value, sd) in row.items():
            require(math.isfinite(value) and math.isfinite(sd) and sd>0, 'Invalid estimate or width.')
            scale = prior_sigma(key, common.NOM[element])
            require(scale==common.scale(element,key), 'Prior scale mismatch.')
            labels[element+'.'+key] = common.label(sd/scale)
    if reference is None:
        return dict(estimates=estimate, identifiability=labels,
                    classes=dict(Counter(labels.values())), arithmetic=None)
    metrics = score(dict(estimates=estimate, identifiability=labels), reference, common.NOM)
    require(len(metrics['rows'])==len(labels)==52, 'Incomplete score vector.')
    return dict(estimates=estimate, identifiability=labels,
                classes=dict(Counter(labels.values())),
                arithmetic={k:metrics[k] for k in ('accuracy','interval','total')})


def run(custom=None):
    sys.path[:0] = [str(ROOT/'offline'), str(RC), str(LEGACY), str(LEGACY/'level324')]
    import fixture
    import numpy, scipy, numba, llvmlite

    import acquire3, records
    case = records.example(fixture.manufacture()) if custom is None else records.read_json(custom)
    rows = records.unpack(case, acquire3.schedule())
    availability = records.support(rows)
    original, corrected = infer(rows)
    # Only record fit use after both numerical paths return successfully.
    availability.update(source_stage='reported_ok', baseline_stage='reported_ok',
                        optional_stage='returned', offline_fallback_used=False)
    reference = fixture.reference() if custom is None else None
    before = grade(original, reference)
    after = grade(corrected, reference)
    for name in ('records','fixture','score','common','acquire3','design_policy','study_blank','sourcefit','paired',
                 'gfit','correction','guarded','emtwin.RaySim','emtwin.MicroscopeBuilder','emtwin.aberrations'):
        require(Path(sys.modules[name].__file__).resolve().is_relative_to(ROOT), 'Non-local implementation: '+name)
    return dict(kind=('Manufactured L3 algebraic check only. Not a performance measurement.'
                      if custom is None else 'Saved summaries only. True parameters are unknown.'),
                support=availability, instrument=case['instrument'],origin=case['origin'],
                calibration=('nominal design plus 0.0025 lens hysteresis' if custom is None else 'supplied summaries'),
                interpretation='Marginal, model-dependent widths. No simultaneous or hardware guarantee.',
                summary_rows=len(rows),camera_calls=0,billed_units=0,
                parameters=52,unchanged_outside_gun=49,
                versions={name.__name__:name.__version__ for name in (numpy,scipy,numba,llvmlite)},
                reference=reference, before_optional_gun_update=before, after_optional_gun_update=after), case


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--input',type=Path,help='one compatible simulation summary JSON without target labels')
    action.add_argument('--export-example',type=Path,help='save manufactured input only to a new JSON outside the build')
    parser.add_argument('--output',type=Path,help='optional new local JSON report, outside the build')
    options=parser.parse_args()
    destinations=[p for p in (options.output,options.export_example) if p is not None]
    require(len(set(p.resolve() for p in destinations))==len(destinations),'Choose distinct output paths.')
    for destination in destinations:
        require(destination.suffix.lower()=='.json' and destination.parent.is_dir()
                and not destination.exists() and not destination.is_symlink()
                and not destination.resolve().is_relative_to(ROOT),
                'Choose an unused .json path outside the build in an existing folder.')
    require(__debug__, 'Run Python without optimization.')
    sys.dont_write_bytecode=True
    for k in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k]='1'
    sys.addaudithook(no_network)
    verify_files()
    with tempfile.TemporaryDirectory(prefix='geometry-offline-') as scratch:
        os.environ.update(NUMBA_CACHE_DIR=scratch, MPLCONFIGDIR=scratch)
        result,case=run(options.input)
    if options.export_example:
        with options.export_example.open('x',encoding='utf-8') as stream:
            json.dump(case,stream,allow_nan=False,indent=2)
            stream.write('\n')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if options.output:
        with options.output.open('x',encoding='utf-8') as stream:stream.write(raw)
    print('Manufactured analytical fixture only  |  102 summary rows  |  0 camera calls'
          if options.input is None else 'User-supplied simulation summaries  |  102 rows  |  0 camera calls')
    support=result['support']
    print('Occupied gun slots',support['visible_gun_slots'],'| edge and flux',support['feature_gun_slots'])
    print('Centroids used in baseline',support['baseline_gun_slots'],'| optional correction',support['eligible_gun_slots'])
    print('Both offline stages returned. No fallback used.',support['message'])
    if support['limited'] or support['baseline_limited']:
        print('Incomplete centroid support. Withhold physical interpretation of the fitted position.')
    if options.input:print('No score computed. No independent target was supplied.')
    print('52 estimates and positive widths checked. All 49 non-gun pairs are unchanged.')
    for caption,key in [('Before optional gun update','before_optional_gun_update'),
                        ('After optional gun update','after_optional_gun_update')]:
        s=result[key]['arithmetic']
        if s is not None:print(f"{caption:<29} accuracy {s['accuracy']:.6f}   interval {s['interval']:.6f}   total {s['total']:.6f}")
    print('Gun deflector z (mm)      estimate      local SD     class')
    for title,key in [('Baseline','before_optional_gun_update'),('Updated fit','after_optional_gun_update')]:
        d=result[key]
        x,w=d['estimates']['gun_deflector']['z_mm']
        print(f"{title:<21} {x:12.6f}  {w:12.6f}     {d['identifiability']['gun_deflector.z_mm']}")
    if options.input is None:
        print('The reference deflector position is 337.7 mm. This manufactured example cannot establish accuracy.')
        print('Input model and inverse share equations. The four off-axis spot widths are illustrative.')
    print('Local SD is model-dependent. No simultaneous coverage or hardware claim.')
    if options.output:print('New local JSON written.')


if __name__=='__main__':
    os.umask(0o077)
    try:
        main()
    except (ArithmeticError,AssertionError,ValueError,RuntimeError,ImportError,OSError,TypeError,KeyError,RecursionError) as exc:
        print('Offline check withheld.',str(exc),file=sys.stderr)
        sys.exit(2)
