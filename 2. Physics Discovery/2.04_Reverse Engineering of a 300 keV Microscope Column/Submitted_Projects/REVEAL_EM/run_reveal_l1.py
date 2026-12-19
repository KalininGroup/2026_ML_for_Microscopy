"""REVEAL-EM integrated L1 candidate: baseline, then bounded scientific recovery.
External authorized camera server only. No scorer, hidden truth, or server restart.
Preview on any L1 server; execution requires zero acquisitions.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'l1_baseline'
REC=ROOT/'l1_recovery'
RUNS=Path.home()/'REVEAL-EM-results'
KNOWN_FAILURES=(
    'insufficient valid grating features',
    'Rotation-slope initialization inconsistent with allowed bounds',
    'Inspect invalid pairs before fitting',
)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    p.add_argument('--mode',choices=['auto','recovery'],default='auto')
    args=p.parse_args()
    from mlm3.column_oracle.client import ColumnClient
    c=ColumnClient(host='127.0.0.1',port=8790)
    info=c.info()
    seed=int(info['seed']); start=int(info['acquisitions']); budget=int(info['budget'])
    if info['level']!='L1':raise SystemExit('L1 server required')
    print('SERVER',json.dumps(info),flush=True)
    if not args.execute:
        print('PREVIEW ONLY. No image acquisitions. Mode:',args.mode,
              'Maximum planned images on a fresh server:',194 if args.mode=='auto' else 102,
              'Execution allowed:',start==0 and budget==3000,flush=True)
        return
    if start!=0 or budget!=3000:
        raise SystemExit('Execution requires a fresh authorized L1 server, zero acquisitions, budget 3000. Existing session preserved.')
    env=os.environ.copy()
    env.update(REVEAL_SEED=str(seed),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='2')
    out=RUNS/datetime.now().strftime('L1_integrated_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__)]+list(BASE.glob('*.py'))+list(REC.glob('*.py'))
    manifest=dict(seed=seed,level='L1',mode=args.mode,status='running',start_count=start,steps=[],
                  source_sha256={str(x.relative_to(ROOT)):digest(x) for x in files})
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    save();print('RUN DIRECTORY',out,flush=True)
    def run(script,prefix,*a):
        before=set(RUNS.glob(prefix+'*'))
        logfile=out/(script.stem+'.log')
        # Preserve complete process logs while streaming progress.
        tail=[]
        with logfile.open('w',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,str(script),*map(str,a)],env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            for line in proc.stdout:
                log.write(line);log.flush()
                print(line,end='',flush=True)
                tail.append(line)
                if len(tail)>120:tail.pop(0)
            code=proc.wait()
        new=set(RUNS.glob(prefix+'*'))-before
        count=int(c.info()['acquisitions'])
        entry=dict(script=str(script.relative_to(ROOT)),exit_code=code,acquisitions=count,
                   log=logfile.name,run_directories=sorted(str(x) for x in new))
        manifest['steps'].append(entry);save()
        if code==0 and len(new)!=1:raise RuntimeError('Unexpected run directory count')
        return code,next(iter(new)) if len(new)==1 else None,''.join(tail)
    def require(result):
        code,path,tail=result
        if code!=0:raise RuntimeError('Recovery stage failed; see manifest and logs')
        return path
    try:
        candidate=None
        if args.mode=='auto':
            code,path,tail=run(BASE/'run_l1.py','L1_baseline_','--execute')
            if code==0:
                candidate=path/'submission.json';manifest['route']='baseline'
            else:
                reason=next((x for x in KNOWN_FAILURES if x in tail),None)
                if reason is None:
                    raise RuntimeError('Unclassified baseline failure; stopping rather than concealing a software or connection error')
                manifest['fallback_reason']=reason;save()
                print('AUTO_RECOVERY',reason,flush=True)
        if candidate is None:
            before_recovery=int(c.info()['acquisitions'])
            if before_recovery+102>budget:raise RuntimeError('Insufficient remaining image budget')
            survey=require(run(REC/'g15_recovery_survey.py','G8_recovery_','--seed',seed))
            joint=require(run(REC/'g15_recovery_joint.py','L1_recovery_joint_',survey))
            candidate=joint/'submission.json';manifest['route']='recovery'
            result=json.loads((joint/'fit.json').read_text(encoding='utf-8'))
            if digest(candidate)!=result['submission_sha256']:raise RuntimeError('Recovery hash mismatch')
            if int(c.info()['acquisitions'])!=before_recovery+102:raise RuntimeError('Unexpected recovery count')
        sub=json.loads(candidate.read_text(encoding='utf-8'))
        count=int(c.info()['acquisitions'])
        assert sub['level']=='L1' and sub['seed']==seed and sub['acquisitions']==count
        required={n:{'gain','half_width_mm','z_mm'} for n in ['diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2']}
        required.update({n:{'gain_mT_per_unit','rotation_deg','z_mm'} for n in ['image_deflector_upper','image_deflector_lower']})
        assert set(sub['estimates'])==set(required)
        assert set(sub['identifiability'])=={n+'.'+k for n,ps in required.items() for k in ps}
        for n,ps in required.items():
            assert set(sub['estimates'][n])==ps
            for k in ps:
                x,sd=sub['estimates'][n][k]
                assert math.isfinite(x) and math.isfinite(sd) and sd>0
                assert sub['identifiability'][n+'.'+k] in ['well','coarse','not']
        dest=out/'submission.json';shutil.copyfile(candidate,dest)
        assert digest(dest)==digest(candidate)
        manifest.update(status='completed_candidate',acquisitions=count,submission_sha256=digest(dest),
                        source_submission=str(candidate),limitations='Experimental recovery; provisional local uncertainty, no evaluator invoked.')
        save();print('FROZEN_SUBMISSION',dest,digest(dest),flush=True)
    except Exception as exc:
        manifest.update(status='failed',error=repr(exc))
        try:manifest['acquisitions']=int(c.info()['acquisitions'])
        except Exception:pass
        save();raise
if __name__=='__main__':main()
