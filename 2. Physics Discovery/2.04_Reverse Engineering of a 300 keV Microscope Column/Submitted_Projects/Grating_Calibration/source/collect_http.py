"""Collect unchanged baseline features and known-tilt features via official client.

No unknown ColumnOracle object is constructed in this process. Original baseline
centroid_mm, angle90, and the author's grating_period functions are reused.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from column_transport import Endpoint,make_client,AcquisitionSession,import_official

X=[.3633312010970541,.15167039373330102,-.19365711306982433,-.08190323842760026]
Y=[-.1516703937397151,.3633312010915143,.08190323843720017,-.19365711306166014]
COMMIT='82263a15a1d7be477c970e7fa24680b154ec2aea'

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

def collect(edmore_root,baseline_dir,endpoint,output,seed_label,include_tilt=True):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    if (out/'paired.json').exists():raise FileExistsError('Refusing to replace measured feature files')
    client=make_client(edmore_root,endpoint)
    if int(client.state()['acquisitions'])!=0:raise RuntimeError('A fresh public practice job is required; existing acquisitions are not reset or hidden')
    session=AcquisitionSession(client,out/'frames',68 if include_tilt else 40)
    root=Path(edmore_root);bdir=Path(baseline_dir)
    paired_helper=load_module('reference_paired_camera',bdir/'paired_camera.py')
    grid_helper=load_module('reference_public_grid',bdir/'public_grid.py')
    author=load_module('official_grating_helper',root/'challenges/column-reverse-engineering/examples/quickstart.py')
    from tem_twin3.column_oracle.identifiability import default_design
    start=time.perf_counter();delta=.3
    def configure(c3,view=1.,specimen=True):
        session.call('reset');session.call('set_lens',name='c3_lens',excitation=c3)
        session.call('set_lens',name='intermediate_lens',excitation=view)
        session.call('set_specimen',inserted=specimen)
    def paired_shot(view,deflector=None,axis=0,amplitude=0.):
        configure(.5,view)
        if deflector:
            xy=(amplitude,0.) if axis==0 else (0.,amplitude)
            session.call('set_deflector',name=deflector,x=xy[0],y=xy[1])
        label=f'paired-{view:.2f}-{deflector or "zero"}-{axis}-{amplitude:+.1f}'
        split='holdout' if view==1.03 else 'train'
        shot=session.acquire(label,split=split,setting={'c3':.5,'intermediate':view,'deflector':deflector,'axis':axis,'amplitude':amplitude})
        return np.stack((paired_helper.centroid_mm(shot['image'],shot['pixel_size_m']),
                         paired_helper.centroid_mm(shot['image'],shot['pixel_size_m'],128)))
    rows=[]
    for view in (.97,1.,1.03):
        zero=paired_shot(view)
        for name in ('image_deflector_upper','image_deflector_lower'):
            for axis in (0,1):
                plus=paired_shot(view,name,axis,delta);minus=paired_shot(view,name,axis,-delta)
                rows.append(dict(intermediate_lens=view,deflector=name,axis='xy'[axis],plus=plus.tolist(),minus=minus.tolist(),
                    zero=zero.tolist(),odd_mm_per_unit=((plus-minus)/(2*delta)).tolist(),even_mm=((plus+minus)/2-zero).tolist()))
        print('Collected paired view',view,flush=True)
    paired=dict(source='official ColumnClient camera only',revision=COMMIT,seed=seed_label,
        context=dict(c3=.5,intermediate=[.97,1.,1.03],binning=2,exposure_s=.01,delta_unit=delta),
        centroid_rows=['full_sensor','fixed_256px_central_crop'],n_exposures=27,results=rows)
    (out/'paired.json').write_text(json.dumps(paired,indent=2)+'\n')
    rows=[]
    for i,setting in enumerate(default_design('L1',rich=False)):
        configure(.5)
        for name,v in setting['lens'].items():session.call('set_lens',name=name,excitation=v)
        for name,xy in setting['deflector'].items():session.call('set_deflector',name=name,x=xy[0],y=xy[1])
        shot=session.acquire(f'grid-{i}',split='holdout' if i in (4,8,11) else 'train',setting=setting)
        im=shot['image'];cy,cx=np.array(im.shape)//2;roi=im[cy-128:cy+128,cx-128:cx+128]
        pitch,angle=author.grating_period(roi,shot['pixel_size_m'],pad=4);mag=pitch/author.GRATING_PERIOD_M
        if not np.isfinite(mag) or mag<=0:raise RuntimeError('Reference grating estimator produced invalid magnitude')
        rows.append(dict(setting_id=i,settings=setting,mag=float(mag),raw_angle_deg=float(angle),
            rotation_rad_mod90=float(grid_helper.angle90(np.deg2rad(angle))),pixelsize_m=shot['pixel_size_m'],
            sum_counts=int(roi.sum(dtype=np.uint64))))
        print('Collected reference grid',i,flush=True)
    grid=dict(revision=COMMIT,source='official ColumnClient camera only; original baseline FFT',seed=seed_label,
        c3=.5,binning=2,exposure_s=.01,fft_pad=4,n_exposures=13,results=rows)
    (out/'grid.json').write_text(json.dumps(grid,indent=2)+'\n')
    if session.acquisitions!=40:raise RuntimeError('Baseline frame count mismatch')
    if include_tilt:
        commands={'x':X,'y':Y};rows=[];raw=[]
        for rep in range(2):
            for view in (1.,1.06):
                states={'zero':np.zeros(4),'xp':np.array(X),'xm':-np.array(X),'yp':np.array(Y),'ym':-np.array(Y),
                        'x_halfp':np.array(X)/2,'x_halfm':-np.array(X)/2};features={}
                for state,command in states.items():
                    configure(1.,view,specimen=False)
                    session.call('set_deflector',name='beam_deflector_upper',x=float(command[0]),y=float(command[1]))
                    session.call('set_deflector',name='beam_deflector_lower',x=float(command[2]),y=float(command[3]))
                    shot=session.acquire(f'tilt-{rep}-{view:.2f}-{state}',split='holdout' if state.startswith('x_half') else 'train',
                        setting={'c3':1.,'intermediate':view,'beam_deflectors':command.tolist(),'specimen':False})
                    features[state]=paired_helper.centroid_mm(shot['image'],shot['pixel_size_m'])*1e-3
                    raw.append(dict(rep=rep,view=view,state=state,centroid_m=features[state].tolist()))
                for axis in ('x','y','x_half'):
                    plus=features[axis+'p'];minus=features[axis+'m'];zero=features['zero']
                    rows.append(dict(intermediate_lens=view,replicate=rep,axis=axis,
                        symmetric_shift_m=((plus-minus)/2).tolist(),even_m=((plus+minus)/2-zero).tolist()))
                print('Collected known tilt',rep,view,flush=True)
        tilt=dict(seed=seed_label,commands=commands,source='camera-only known-input response',n_exposures=28,
            input_tilt_rad=.005,c3=1.,results=rows,raw_centroids=raw)
        (out/'tilt.json').write_text(json.dumps(tilt,indent=2)+'\n')
    session.call('reset');session.save_audit()
    total=session.acquisitions;expected=68 if include_tilt else 40
    if total!=expected:raise RuntimeError('Total frame count mismatch')
    report=dict(seed_label=seed_label,n_acquisitions=total,n_train_frames=48 if include_tilt else 28,
        n_holdout_frames=20 if include_tilt else 12,elapsed_s=time.perf_counter()-start,
        client_entry='official ColumnClient',unknown_instance_methods='public controls, acquire, state only',
        continuous_server_acquisition_stream=True,info_or_truth_requested=False,
        files={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['paired.json','grid.json']+(['tilt.json'] if include_tilt else [])})
    (out/'collection.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--edmore-root',required=True);p.add_argument('--baseline-dir',required=True)
    p.add_argument('--url',required=True);p.add_argument('--auth-env');p.add_argument('--auth-header',default='Authorization')
    p.add_argument('--auth-prefix',default='Bearer ');p.add_argument('--output',required=True);p.add_argument('--seed-label',type=int,required=True)
    p.add_argument('--base-only',action='store_true');a=p.parse_args()
    collect(a.edmore_root,a.baseline_dir,Endpoint(a.url,a.auth_env,a.auth_header,a.auth_prefix),a.output,a.seed_label,not a.base_only)
