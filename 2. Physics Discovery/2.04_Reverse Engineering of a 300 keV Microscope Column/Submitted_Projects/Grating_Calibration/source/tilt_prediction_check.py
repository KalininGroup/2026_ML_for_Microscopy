"""Frozen-estimate camera prediction check, no fitting and no scoring.

Evaluates both estimates on the same half-amplitude and repeated tilt frames.
Only our separately constructed public model supplies predicted camera rays.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tem_twin3.column_oracle.identifiability import NominalModel

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);a=p.parse_args()
    run=Path(a.run_dir);freeze=json.loads((run/'freeze.json').read_text())
    dest=run/'tilt-prediction-check.json'
    if dest.exists():raise FileExistsError('Refusing to overwrite frozen-estimate prediction check')
    data=json.loads((run/'features/tilt.json').read_text());rows=data['results']
    measured=np.array([r['symmetric_shift_m'] for r in rows]);test=np.array([r['axis']=='x_half' for r in rows])
    model=NominalModel('L1');results=[]
    for entry in freeze['fits']:
        path=run/entry['submission']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Frozen estimate changed')
        est=json.loads(path.read_text())['estimates']
        model.set_params({(name,key):pair[0] for name,d in est.items() for key,pair in d.items()})
        cache={};pred=[]
        for row in rows:
            tag=(row['intermediate_lens'],row['axis'])
            if tag not in cache:
                axis='x' if row['axis']=='x_half' else row['axis']
                command=np.array(data['commands'][axis])*(.5 if row['axis']=='x_half' else 1.)
                camera=[]
                for sign in (1,-1):
                    model.reset();model.set_lens('c3_lens',1.)
                    model.set_lens('intermediate_lens',row['intermediate_lens']);model.set_specimen(False)
                    model.set_deflector('beam_deflector_upper',*(sign*command[:2]))
                    model.set_deflector('beam_deflector_lower',*(sign*command[2:]))
                    v,_=model.observables();camera.append(v[4:6])
                cache[tag]=(camera[0]-camera[1])/2
            pred.append(cache[tag])
        err=np.array(pred)-measured
        results.append(dict(variant=entry['variant'],submission_sha256=entry['sha256'],
            train_rmse_um=float(1e6*np.sqrt(np.mean(err[~test]**2))),
            half_heldout_rmse_um=float(1e6*np.sqrt(np.mean(err[test]**2))),
            half_heldout_fixed_2um_noise_coverage=float(np.mean(abs(err[test])<=1.96*2e-6)),
            half_errors_um=(err[test]*1e6).tolist()))
    controls=[]
    for view in sorted({r['intermediate_lens'] for r in rows}):
        full=[];half=[]
        for rep in (0,1):
            full.append(next(measured[i] for i,r in enumerate(rows) if r['intermediate_lens']==view and r['replicate']==rep and r['axis']=='x'))
            half.append(next(measured[i] for i,r in enumerate(rows) if r['intermediate_lens']==view and r['replicate']==rep and r['axis']=='x_half'))
        full=np.array(full);half=np.array(half)
        controls.append(dict(intermediate_lens=view,full_x_repeat_component_sd_um=float(1e6*np.sqrt(np.mean(np.var(full,axis=0,ddof=1)))),
            half_linearity_component_rmse_um=float(1e6*np.sqrt(np.mean((half-full/2)**2))),
            full_x_mean_shift_um=(full.mean(axis=0)*1e6).tolist()))
    out=dict(seed=freeze['job_label'],acquisitions=freeze['acquisitions'],results=results,repeated_camera_controls=controls,
        fitting_performed=False,scoring_performed=False,coverage_note='8 half-amplitude scalar components per seed; fixed noise-only bounds, not parameter coverage. No cases excluded.')
    dest.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
