"""Render-vs-chief calibration on OWN public models, never on hidden instances.

Known synthetic parameters are generated before rendering. Models 0/1/2 set a
noise budget; 3/4 assess it. No practice truth/scorer/client internals are used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

X=np.array([.3633312010970541,.15167039373330102,-.19365711306982433,-.08190323842760026])
Y=np.array([-.1516703937397151,.3633312010915143,.08190323843720017,-.19365711306166014])

def centroid(img,px):
    v=img.astype(float);total=v.sum();n=len(v);u=np.arange(n)-(n-1)/2
    return np.array([v.sum(0)@u,-v.sum(1)@u])*px/total

def main():
    p=argparse.ArgumentParser();p.add_argument('--edmore-root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(Path(a.edmore_root)/'vendor/talos-twin'))
    from tem_twin3.column_oracle.identifiability import NominalModel
    rng=np.random.default_rng(2026121404);protocol=dict(n_models=5,train_models=[0,1,2],validation_models=[3,4],
        synthetic_seed=2026121404,parameter_scale_prior_sigma=.5,replicates=2,views=[1.,1.06],
        c3=1.,specimen=False,sigma_floor_m=2e-6,unknown_instance_access=False)
    frozen=out/'protocol.json'
    if frozen.exists():raise RuntimeError('Refusing to overwrite frozen calibration')
    frozen.write_text(json.dumps(protocol,indent=2)+'\n');records=[];parameters=[];start=time.perf_counter()
    for index in range(5):
        model=NominalModel('L1');nominal=model.nominal();keys=sorted((n,k) for n,d in model.hidden_parameters().items() for k in d)
        fixed={'z_mm':2.,'gain':.05,'rotation_deg':5.}
        scales=np.array([.15*nominal[n][k] if k=='half_width_mm' else .1*nominal[n][k] if k=='gain_mT_per_unit' else fixed[k] for n,k in keys])
        base=np.array([nominal[n].get(k,1.) for n,k in keys]);delta=np.zeros(18) if index==0 else rng.normal(0,.5,size=18)
        values=base+scales*delta;model.set_params(dict(zip(keys,values)))
        parameters.append(dict(index=index,source='SELF-GENERATED KNOWN MODEL; NOT PRACTICE TRUTH',
            normalized_parameters=delta.tolist(),keys=['.'.join(k) for k in keys]))
        for rep in range(2):
            for view in (1.,1.06):
                for label,command in [('zero',np.zeros(4)),('xp',X),('xm',-X),('yp',Y),('ym',-Y)]:
                    model.reset();model.set_lens('c3_lens',1.);model.set_lens('intermediate_lens',view)
                    model.set_specimen(False);model.set_deflector('beam_deflector_upper',*command[:2]);model.set_deflector('beam_deflector_lower',*command[2:])
                    ideal,_=model.observables();predicted=ideal[4:6].copy() # OWN known model, not hidden server
                    shot=model.acquire(exposure_s=.01,binning=2);observed=centroid(shot['image'],shot['pixel_size_m'])
                    records.append(dict(model=index,split='train' if index<3 else 'validation',replicate=rep,view=view,
                        state=label,observed_m=observed.tolist(),predicted_m=predicted.tolist()))
                    (out/'render_records.json').write_text(json.dumps(dict(protocol=protocol,records=records,
                        known_model_inputs=parameters,elapsed_s=time.perf_counter()-start),indent=2)+'\n')
                print('known public model',index,'replicate',rep,'view',view,flush=True)
    responses=[]
    for index in range(5):
        for view in (1.,1.06):
            for axis in ('x','y'):
                observed=[];predicted=[]
                for rep in range(2):
                    rows={r['state']:r for r in records if r['model']==index and r['view']==view and r['replicate']==rep}
                    observed.append((np.array(rows[axis+'p']['observed_m'])-rows[axis+'m']['observed_m'])/2)
                    predicted.append((np.array(rows[axis+'p']['predicted_m'])-rows[axis+'m']['predicted_m'])/2)
                err=np.mean(observed,axis=0)-np.mean(predicted,axis=0)
                responses.append(dict(model=index,split='train' if index<3 else 'validation',view=view,axis=axis,
                    residual_m=err.tolist(),repeat_sd_m=np.std(observed,axis=0,ddof=1).tolist()))
    train=np.array([r['residual_m'] for r in responses if r['split']=='train'])
    validation=np.array([r['residual_m'] for r in responses if r['split']=='validation'])
    sigma=max(2e-6,float(np.sqrt(np.mean(train*train))))
    result=dict(label='PUBLIC OWN-MODEL RENDER/CHIEF ERROR CALIBRATION, NOT HIDDEN-TRUTH COVERAGE',
        sigma_tilt_component_m=sigma,training_component_rms_m=float(np.sqrt(np.mean(train*train))),
        validation_component_rms_m=float(np.sqrt(np.mean(validation*validation))),
        validation_95pct_component_coverage=float(np.mean(abs(validation)<=1.96*sigma)),
        validation_models=2,validation_components=int(validation.size),responses=responses,
        n_camera_acquisitions=len(records),elapsed_s=time.perf_counter()-start,
        limitation='Only two heldout self-generated models; marginal component diagnostic, not calibrated 18-parameter coverage.')
    (out/'calibration_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
