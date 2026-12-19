#!/usr/bin/env python3
"""Check intact local files, analytical examples and the cold L3 numerical path."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT=Path(__file__).resolve().parent
ARCHIVE='1a923bb834b8256a19234b69902883c938c396981525efbbb151e34dea45b9dd'
LAUNCHER='7e000664a890d9d5fa1829561b7b85ac51baff749b1cac4bb0e746d2de6cdb69'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def call(*args, status=0, site=False):
    run=subprocess.run([sys.executable,'-IB' if site else '-IBS',*args],
                       cwd=ROOT,text=True,capture_output=True,timeout=180)
    check(run.returncode==status, f'{args[0]} exit {run.returncode}, expected {status}. '+run.stderr[-800:])
    return run.stdout


def integrity():
    seen=set()
    for line in (ROOT/'software.sha256').read_text().splitlines():
        digest,key=line.split('  ',1)
        p=ROOT/key
        check(p.resolve().is_relative_to(ROOT) and not p.is_symlink() and key not in seen
              and hashlib.sha256(p.read_bytes()).hexdigest()==digest, 'Unexpected file '+key)
        seen.add(key)
    check({'demo.py','solve.py','test_support.py','tests/test_inputs.py','tests/test_receipt.py','examples/measurement-template.json',
           'offline/score.py','solver-inventory.json','receipt.py'}<=seen,'Incomplete software inventory.')
    indexed=json.loads((ROOT/'solver-inventory.json').read_text())
    check(indexed['sha256']==ARCHIVE and indexed['installed']['solve.py']==LAUNCHER,
          'Candidate identity differs.')
    check(len(indexed['installed'])==53 and indexed['members']==61 and len(indexed['omitted'])==8,
          'Unexpected source inventory.')
    for name,h in indexed['installed'].items():
        check(name in seen and hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,
              'Unexpected launcher component '+name)
    check(not (ROOT/'legacy'/'solve.py').exists(),'A second launcher is present.')
    usage=call('solve.py','--help')
    check(all(k in usage for k in ('--level','--url','--out','--seed','--team')),
          'Organizer arguments changed.')
    print('Verified 53 unchanged deployment members including the patched L3 launcher.')
    print(call('tests/test_receipt.py').strip())


def simple(tmp):
    for mode,low,high,rank in [('four',5.549,5.551,1),('registered_fine',.083,.084,2),
                               ('registered_coarse',.81,.82,2)]:
        filename=f'examples/{mode}.json'
        check(json.loads(call('make_example.py',mode))==json.loads((ROOT/filename).read_text()),'Fixture drift.')
        result=json.loads(call('observability.py',filename))
        check(result['rank_height_and_gain']==rank and low<result['worst_error_mm']<high and
              result['tolerance'][0]['chosen_estimate_supported']==(mode=='registered_fine'),mode)
        if rank==1:
            check(result['feasible_height_mm']==[332.7,342.7] and result['minimax_radius_mm']==5,'Height range.')
    call('observability.py','examples/unknown_calibration.json',status=2)
    csv=ROOT/'examples/positions.csv'
    args=['--planned','3','--limit-um','10','--confirmed-grid']
    positions=json.loads(call('positions.py',csv,*args))
    check(positions['trials']==3 and positions['within_limit']==positions['moved_closer']==2 and
          float(positions['after_um'])==9 and positions['measurements'][0]['within_limit'],'Distance or boundary.')
    altered=tmp/'altered.csv'
    for original,replacement in [('um,','nm,'),('f02','f01'),('f01,target,up','f01,target,down'),
                                 ('g1,um','g2,um'),('f06,returned','f06,target')]:
        altered.write_text(csv.read_text().replace(original,replacement,1))
        call('positions.py',altered,*args,status=2)
    altered.write_text(csv.read_text().replace('16.1,0','16.10000000000000000000001,0'))
    check(json.loads(call('positions.py',altered,*args))['within_limit']==1,'Decimal threshold.')
    call('positions.py',csv,*args[:-1],status=2)
    print('Verified three height bounds, detector returns, decimal edge and refusals.')


def check_score(report):
    art=json.loads(Path(report).read_text())
    check(art['origin']=='analytical' and art['instrument']=='manufactured' and
          art['summary_rows']==102 and art['billed_units']==art['camera_calls']==0 and
          all(art['support'][k]==[1,2,3,4] for k in ('eligible_gun_slots','visible_gun_slots',
              'feature_gun_slots','baseline_gun_slots')) and art['support']['offline_fallback_used'] is False
          and art['support']['source_stage']=='reported_ok' and art['support']['optional_stage']=='returned'
          and art['support']['baseline_stage']=='reported_ok','Unexpected example.')
    public=ROOT/'legacy/level324'
    nominal=json.loads((public/'public_nominal.json').read_text())
    keys=json.loads((public/'public_parameters.json').read_text())
    pairs=[(e,k) for e in keys for k in keys[e]]
    expected={e:{k:.0025 if k=='hysteresis' else nominal[e][k] for k in keys[e]} for e in keys}
    check(art['reference']==expected and len(pairs)==52,'Wrong reference.')
    before,after=[art[k+'_optional_gun_update'] for k in ('before','after')]
    for record,target,height in [(before,.979419,337.700000),(after,.962669,339.530406)]:
        estimates=record['estimates']
        check({e:sorted(v) for e,v in estimates.items()}==keys,'Expected all 52 estimates.')
        acc=[];interval=[]
        for e,k in pairs:
            x,w=estimates[e][k]
            check(w>0 and math.isfinite(w) and math.isfinite(x),'Invalid estimate or width.')
            prior={'z_mm':2.,'gain':.05,'hysteresis':.002,'half_width_mm':.15*nominal[e].get(k,1.),
                   'rotation_deg':5.,'gain_mT_per_unit':.1*nominal[e].get(k,1.)}[k]
            d=abs(x-expected[e][k])/prior
            s=w/prior
            acc.append(max(0.,1.-d))
            interval.append(1./(1.+s+10.*max(0.,d-2.*s)))
            check(record['identifiability'][e+'.'+k]==('well' if s<.1 else 'coarse' if s<.5 else 'not'),
                  'Wrong class.')
        a=sum(acc)/52
        i=sum(interval)/52
        for k,v in dict(accuracy=a,interval=i,total=.6*a+.4*i).items():
            check(abs(record['arithmetic'][k]-v)<1e-12,'Score mismatch.')
        check(abs(.6*a+.4*i-target)<5e-5,'Numerical regression drift.')
        check(abs(estimates['gun_deflector']['z_mm'][0]-height)<.005,'Height drift.')
    check(all(before['estimates'][e][k]==after['estimates'][e][k] for e,k in pairs if e!='gun_deflector'),
          'Non-gun changes.')
    x,w=after['estimates']['gun_deflector']['z_mm']
    check(abs(x-337.7)>2*w,'Expected the narrower interval to miss.')
    print('Verified both scores, classes, 49 unchanged pairs and the adverse height example.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--quick',action='store_true',help='standard library only, omit the numerical fit')
    group.add_argument('--report',type=Path,help='check existing manufactured demo arithmetic instead of rerunning')
    parser.add_argument('--roundtrip',action='store_true',help='compare the unlabelled input route with the manufactured fit')
    args=parser.parse_args()
    if args.quick and args.roundtrip:parser.error('A round trip requires the numerical checks.')
    if not __debug__:raise ValueError("Execute tests without optimization.")
    integrity()
    with tempfile.TemporaryDirectory(prefix='geometry-test-') as folder:
        tmp=Path(folder)
        simple(tmp)
        if not args.quick:
            print(call('test_support.py',site=True).strip())
            print(call('tests/test_inputs.py',site=True).strip())
            output=args.report or tmp/'result.json'
            if not args.report:print(call('demo.py','--output',output,site=True).strip())
            check_score(output)
            if args.roundtrip:
                supplied=tmp/'user.json'
                print(call('demo.py','--input','examples/measurement-template.json','--output',supplied,site=True).strip())
                checked=json.loads(output.read_bytes())
                user=json.loads(supplied.read_bytes())
                check(user['reference'] is None and user['camera_calls']==0,'Unexpected user reference or charge.')
                for slot in ('before_optional_gun_update','after_optional_gun_update'):
                    check(user[slot]['arithmetic'] is None, 'A user report evaluated a target.')
                    check(user[slot]['estimates']==checked[slot]['estimates'], 'Unlabelled numeric mismatch.')
                    check(user[slot]['identifiability']==checked[slot]['identifiability'],'Mismatch in user classes.')
                print('User-input check passed. Both fits and 52 classes matched, with no target or score.')


if __name__=='__main__':
    os.umask(0o077)
    try:main()
    except (ValueError,ArithmeticError,TypeError,KeyError,IndexError,OSError,subprocess.SubprocessError,RecursionError) as exc:
        print('Verification stopped.',exc,file=sys.stderr)
        sys.exit(2)
