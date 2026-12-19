"""Portable inference-only entry point for the frozen 92-image L1 baseline.
Run against a fresh authorized L1 camera server at 127.0.0.1:8790.
No practice evaluator, server startup, truth access, or automatic restart.
"""
import argparse, hashlib, json, math, os, subprocess, sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUNS=Path.home()/'REVEAL-EM-results'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    from mlm3.column_oracle.client import ColumnClient
    c=ColumnClient(host='127.0.0.1',port=8790)
    info=c.info()
    print('SERVER',json.dumps(info),flush=True)
    if info['level']!='L1' or int(info['acquisitions'])!=0 or int(info['budget'])!=3000:
        raise SystemExit('A fresh authorized L1 server with zero acquisitions and budget 3000 is required. Existing runs are not overwritten.')
    seed=int(info['seed'])
    if not args.execute:
        print('PREVIEW ONLY: no acquisitions. Use --execute on a fresh server.')
        return
    env=os.environ.copy()
    env.update(REVEAL_SEED=str(seed),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='2')
    out=RUNS/datetime.now().strftime('L1_baseline_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    record=dict(seed=seed,level='L1',status='running',start_count=0,steps=[],source_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in ROOT.glob('*.py')})
    def save():
        (out/'manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    save()
    print('RUN DIRECTORY',out,flush=True)
    def step(name,prefix,*a):
        before=set(RUNS.glob(prefix+'*'))
        print('STEP',name,flush=True)
        subprocess.run([sys.executable,str(ROOT/name),*map(str,a)],env=env,check=True)
        new=set(RUNS.glob(prefix+'*'))-before
        if len(new)!=1: raise RuntimeError('Expected exactly one new '+prefix+' run')
        dest=new.pop()
        record['steps'].append(dict(script=name,path=str(dest),acquisitions=int(c.info()['acquisitions'])))
        save()
        return dest
    try:
        repeat=step('g2_repeatability.py','G2_repeat_')
        lens=step('g2_lens_sweep.py','G2_lens_')
        gf=step('g3_angle_global.py','G3_global_',lens,'--mapping','correlated','--generations',35,'--population',8,'--refine',4,'--max-nfev',80)/'global_fit.json'
        mixed=step('g4_mixed_acquisition.py','G4_mixed_')
        jf=step('g4_joint_map_v2.py','G4_joint_v2_',lens,repeat,gf,mixed,'--max-nfev',80)/'joint_fit.json'
        fit=json.loads(jf.read_text(encoding='utf-8'))
        count=int(c.info()['acquisitions'])
        assert count==92 and int(fit['seed'])==seed
        lenses=['diffraction_lens','intermediate_lens','projector_lens_1','projector_lens_2']
        defs=['image_deflector_upper','image_deflector_lower']
        required={n:{'gain','half_width_mm','z_mm'} for n in lenses}
        required.update({n:{'gain_mT_per_unit','rotation_deg','z_mm'} for n in defs})
        assert set(fit['estimates'])==set(required)
        est={};ident={}
        for n,ps in fit['estimates'].items():
            assert set(ps)==required[n]
            est[n]={}
            for k,v in ps.items():
                x=float(v['estimate']); local=float(v['local_sd']); prior=float(v['prior_sd'])
                assert all(math.isfinite(t) for t in [x,local,prior]) and local>=0 and prior>0
                est[n][k]=[x,max(local,.25*prior)]
                ratio=local/prior
                ident[n+'.'+k]='well' if ratio<.1 else ('coarse' if ratio<.5 else 'not')
        sub=dict(team='REVEAL-EM',level='L1',seed=seed,acquisitions=count,estimates=est,identifiability=ident)
        path=out/'submission.json'
        path.write_text(json.dumps(sub,sort_keys=True,indent=2),encoding='utf-8')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        record.update(status='completed_candidate',submission_sha256=digest,acquisitions=count,
                      optimizer_success=fit['success'],boundaries=fit['boundary_parameters'],
                      limitations='Local covariance uncalibrated; quality failures may prevent a result. No evaluator called.')
        save()
        print('FROZEN_SUBMISSION',path,digest,flush=True)
        print('FIT_DIAGNOSTICS',json.dumps(dict(success=fit['success'],boundary=fit['boundary_parameters'],lens_holdout=fit['lens_holdout'],mixed_holdout={k:v for k,v in fit['mixed_holdout'].items() if k!='details'})),flush=True)
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        try:record['acquisitions']=int(c.info()['acquisitions'])
        except Exception:pass
        save()
        raise

if __name__=='__main__':main()
