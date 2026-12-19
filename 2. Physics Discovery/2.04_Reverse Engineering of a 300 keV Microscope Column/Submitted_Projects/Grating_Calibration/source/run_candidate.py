"""User entry point: official-client data collection, capped full-L1 fits, freeze.

This program does not launch a server, call truth/scorer, submit, or publish.
A job label is supplied by the harness or read from documented public info().
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from column_transport import Endpoint,make_client
from collect_http import collect
from submission_schema import validate_submission

def main():
    p=argparse.ArgumentParser();p.add_argument('--edmore-root',required=True)
    p.add_argument('--url');p.add_argument('--auth-env');p.add_argument('--auth-header',default='Authorization');p.add_argument('--auth-prefix',default='Bearer ')
    p.add_argument('--seed-label',type=int);p.add_argument('--output',required=True);p.add_argument('--wrapper-root')
    p.add_argument('--features-dir');p.add_argument('--variant',choices=['baseline','tilt','both'],default='baseline')
    p.add_argument('--team',default='L1 differential camera calibration')
    p.add_argument('--tilt-sigma-m',type=float,default=2e-6);p.add_argument('--baseline-dir',default=str(Path(__file__).resolve().parents[1]/'baseline'))
    a=p.parse_args();root=Path(__file__).resolve().parents[1];out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'freeze.json').exists():raise FileExistsError('Refusing to overwrite frozen candidate outputs')
    if a.features_dir:features=Path(a.features_dir)
    else:
        if not a.url:raise ValueError('--url is required for new measurements')
        endpoint=Endpoint(a.url,a.auth_env,a.auth_header,a.auth_prefix,wrapper_root=a.wrapper_root)
        if a.seed_label is None:
            metadata=make_client(a.edmore_root,endpoint).info()
            if metadata.get('level')!='L1':raise ValueError('Endpoint is not an L1 job')
            a.seed_label=int(metadata['seed'])
        features=out/'features'
        collect(a.edmore_root,a.baseline_dir,endpoint,features,a.seed_label,a.variant!='baseline')
    collection=json.loads((features/'collection.json').read_text())
    if a.seed_label is None:a.seed_label=int(collection['seed_label'])
    if collection['seed_label']!=a.seed_label:raise ValueError('Provided job label does not match feature metadata')
    total=int(collection['n_acquisitions']);env=os.environ.copy()
    env['PYTHONPATH']=str(Path(a.edmore_root)/'vendor/talos-twin');env['PYTHONDONTWRITEBYTECODE']='1'
    variants=['baseline','tilt'] if a.variant=='both' else [a.variant];records=[]
    for variant in variants:
        submission=out/f'{variant}-submission.json';diagnostics=out/f'{variant}-diagnostics.json'
        if submission.exists() or diagnostics.exists():raise FileExistsError('Refusing candidate file overwrite')
        cmd=[sys.executable,str(root/'source/joint_fit_candidate.py'),'--paired',str(features/'paired.json'),
             '--grid',str(features/'grid.json'),'--output',str(diagnostics),'--submission',str(submission),
             '--acquisitions-total',str(total)]
        if variant=='tilt':cmd.extend(['--tilt',str(features/'tilt.json'),'--tilt-sigma-m',str(a.tilt_sigma_m)])
        start=time.perf_counter()
        with (out/f'{variant}-fit.log').open('w') as log:
            result=subprocess.run(cmd,env=env,text=True,stdout=log,stderr=subprocess.STDOUT)
        record=dict(variant=variant,exit_code=result.returncode,elapsed_s=time.perf_counter()-start)
        if result.returncode:raise RuntimeError(f'{variant} fit failed; inspect its local diagnostic log')
        data=json.loads(submission.read_text())
        if data['team']!=a.team:
            data['team']=a.team
            submission.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
        validate_submission(data)
        if data['acquisitions']!=total:raise RuntimeError('Submission does not count all acquisitions')
        record.update(submission=submission.name,sha256=hashlib.sha256(submission.read_bytes()).hexdigest())
        records.append(record);print(json.dumps(record),flush=True)
    freeze=dict(job_label=a.seed_label,acquisitions=total,source_hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root/'source').glob('*.py'))},fits=records,scorer_called=False,
        timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        tilt_sigma_floor_m=a.tilt_sigma_m,training_and_holdout_counted=True)
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2)+'\n');print(json.dumps(freeze,indent=2))

if __name__=='__main__':main()
