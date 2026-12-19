#!/usr/bin/env python3
"""Freeze the 750-image fusion and saved 2,000-image causal/geometry model.
No tuning on validation labels. Refit the unsaved 750-image classifier once;
check its reproduction on development data before extracting validation images.
"""
import argparse, hashlib, json, sys, zipfile, gc
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score
import afm_physics_combined as c
import afm_physics_noise as p
import afm_geometry_corrected as g
import afm_line_detector as line
H=Path.home(); L=H/'AFM_Local'

def readzip(path,name):
    with zipfile.ZipFile(path) as z, z.open(name) as f:
        return pd.read_csv(f,compression='gzip' if name.endswith('.gz') else None)

def scan_prob(m,v,legacy):
    # Same equations as the original pilot; no full-line prediction required.
    f=np.column_stack([v['X'][v['E']],v['D']]); q=p.probs(m['active'],f)
    if m['residual'] is not None:
        q2=np.clip(m['residual'].predict(f)[:,:5],0,1);q2/=np.maximum(q2.sum(1,keepdims=True),p.EPS);q=(q+q2)/2
    u=np.r_[np.prod(1-np.clip(q[:,1:].sum(1),0,.999))**(1/len(q)),np.max(q[:,1:],axis=0)];u/=u.sum()
    direct=p.probs(m['direct'],v['S'][None,:])[0];new=(direct+u)/2
    old=c.normalize(legacy.predict(g.summary(v['X'][::32])[None,:])[:,:5])[0]
    return old,new,(old+new)/2

def classify(m,legacy,paths,d,out,split):
    rows=[]
    for i,path in enumerate(paths):
        v=p.load(path); assert int(v['y'])==int(d.label.iloc[i]); z=scan_prob(m,v,legacy)
        for name,q in zip(['original_geometry','physics_750','fusion_750'],z):
            rows.append(dict(scan_id=d.scan_id.iloc[i],true=int(d.label.iloc[i]),branch=name,prediction=int(q.argmax()),**{f'p{k}':float(q[k]) for k in range(5)}))
        if (i+1)%50==0 or i+1==len(paths): print(f'{split} fixed 750 fusion {i+1}/{len(paths)}',flush=True)
    r=pd.DataFrame(rows);r.to_csv(out/f'{split}_750_predictions.csv',index=False);metrics=[]
    for name,q in r.groupby('branch'):
        cm=confusion_matrix(q.true,q.prediction,labels=range(5));pd.DataFrame(cm).to_csv(out/f'{split}_{name}_confusion.csv',index=False)
        metrics.append(dict(split=split,branch=name,accuracy=float((q.true==q.prediction).mean()),binary_accuracy=float(((q.true>0)==(q.prediction>0)).mean()),macro_f1=float(f1_score(q.true,q.prediction,labels=range(5),average='macro',zero_division=0)),**{f'recall_{k}':float(cm[k,k]/max(1,cm[k].sum())) for k in range(5)}))
    print(pd.DataFrame(metrics).to_string(index=False),flush=True);return r,metrics

def pack(out):
    with zipfile.ZipFile(out/'Final_Validation_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file() and f.suffix in ('.csv','.gz','.json'):z.write(f,f.name)

def validation_manifest(a,d):
    """Recover host paths without requiring the retired V5.1 cache."""
    ids=set(d.scan_id.astype(str))
    def validate(v):
        v=v[(v.dataset=='project') & v.split.isin(['val','validation'])].copy().reset_index(drop=True)
        if len(v)!=50 or not v.scan_id.is_unique or ids&set(v.scan_id) or v.label.value_counts().to_dict()!={k:10 for k in range(5)}:
            raise ValueError('Expected 50 distinct balanced official validation scans')
        v['split']='val'
        for col in ('trace','retrace'):
            if col not in v or not all(Path(str(x)).is_file() for x in v[col]):raise ValueError('Missing original '+col+' files')
        return v
    if not a.project and not a.labels:
        for path in (a.v7/'selected_scans.csv',a.v7/'manifest.csv',L/'V7_Project_Only'/'manifest.csv',a.base/'manifest.csv'):
            if path.is_file():
                try:
                    v=validate(pd.read_csv(path,dtype={'scan_id':str,'group':str}));print('Official manifest:',path,flush=True);return v
                except (ValueError,KeyError,AttributeError):pass
    settings={}; f=a.base/'settings.json'
    if f.is_file():settings=json.loads(f.read_text())
    # Existing training trace paths give the original project tree, not a guess
    # based on the synthetic directory name.
    trace=Path(str(d.trace.iloc[0])).expanduser() if 'trace' in d else None
    ancestors=list(trace.parents) if trace is not None else []
    roots=[Path(x).expanduser() for x in (a.project,settings.get('project')) if x]+ancestors
    candidates=[Path(x).expanduser() for x in (a.labels,settings.get('labels')) if x]
    if not a.labels:
        candidates += [r/'Scan_parameters.csv' for r in roots]
        candidates += [r/'labels'/'Scan_parameters.csv' for r in roots]
        for root in [a.downloads,a.synthetic.parent]:
            if root.is_dir() and not any(x.is_file() for x in candidates):candidates.extend(root.glob('**/Scan_parameters.csv'))
    errors=[]
    for lab in dict.fromkeys(candidates):
        if not lab.is_file():continue
        try:
            q=pd.read_csv(lab,dtype={'scan_id':str});train=q[q.split=='train'];val=q[q.split.isin(['val','validation'])]
            if set(train.scan_id)!=ids or len(val)!=50:raise ValueError('Training scan IDs differ')
            check=d.set_index('scan_id').loc[train.scan_id];
            if not np.array_equal(check.label.to_numpy(int),train.degradation_class.to_numpy(int)) or not np.array_equal(check.onset.to_numpy(int),train.onset_line_zero_based.to_numpy(int)):raise ValueError('Training class/onset mismatch')
            project_roots=[a.project] if a.project else [*roots,lab.parent,*list(lab.parent.parents)]
            for root in dict.fromkeys(project_roots):
                if root is None:continue
                rows=[]
                for x in val.to_dict('records'):
                    sid=x['scan_id'];rows.append(dict(dataset='project',split='val',scan_id=sid,group='project:'+sid,surface=x['sample_category'],pitch=float(x['pixel_size_nm']),label=int(x['degradation_class']),onset=int(x['onset_line_zero_based']),trace=str(root/x['trace_file']),retrace=str(root/x['retrace_file'])))
                try:v=validate(pd.DataFrame(rows))
                except ValueError:continue
                print('Official labels:',lab,'\nProject root:',root,flush=True);return v
            raise ValueError('Could not resolve validation trace/retrace paths')
        except (ValueError,KeyError,AttributeError,TypeError) as e:errors.append(f'{lab}: {e}')
    raise SystemExit('Cannot resolve original validation dataset. Supply --labels /path/to/Scan_parameters.csv --project /path/to/project_root. '+ '; '.join(errors[:4]))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--synthetic',type=Path,default=c.ROOT);ap.add_argument('--matched',type=Path,default=L/'AFM_Physics_Noise_50');ap.add_argument('--combined',type=Path,default=L/'AFM_Physics_Combined');ap.add_argument('--out',type=Path,default=L/'AFM_Final_Validation');ap.add_argument('--v7',type=Path,default=L/'V7_350');ap.add_argument('--base',type=Path,default=L/'V51_Benchmark');ap.add_argument('--engine',type=Path,default=H/'Downloads/AFM_V51');ap.add_argument('--downloads',type=Path,default=H/'Downloads');ap.add_argument('--geometry',type=Path);ap.add_argument('--project',type=Path);ap.add_argument('--labels',type=Path);ap.add_argument('--skip-synthetic-val',action='store_true');ap.add_argument('--check-only',action='store_true');a=ap.parse_args();a.trees=48;a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.downloads/'V6_Research_Prototype'));sys.path.insert(0,str(Path.cwd()));line.init(a.engine,a.downloads)
    gt=g.find_truth(a);d=pd.read_csv(a.v7/'selected_scans.csv',dtype={'scan_id':str,'group':str});d=d[(d.dataset=='project')&(d.split=='train')].reset_index(drop=True);assert len(d)==150 and d.scan_id.is_unique
    vd=validation_manifest(a,d)
    sig=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()[:10];mc=a.matched/f'cache_{sig}_1024_1.0_5.0';matched=[mc/f'g{i:04d}_c{k}_n{j}.npz' for i in range(50) for k in range(5) for j in range(3)];dev=[mc/f'project_{sid}.npz' for sid in d.scan_id];modelpath=a.combined/'C_models.joblib';priorzip=a.matched/'Physics_Noise_Results.zip';assert all(q.is_file() for q in matched+dev+[modelpath,priorzip]),'Missing cached features, saved C model or 750 result ZIP; check directories'
    old=c.old_manifest(a.synthetic,'train');sv=None
    if not a.skip_synthetic_val:
        split='val' if (a.synthetic/'val'/'manifest.csv').exists() else 'validation';sv=c.old_manifest(a.synthetic,split);assert not set(old.group)&set(sv.group),'Synthetic surface seed overlap'
    vtruth=c.truth_for(gt,'val',50);assert set(vd.scan_id)==set(vtruth),'Validation geometry IDs mismatch'
    print(f'Preflight: 750 cached matched scans, 150 challenge dev, 50 official validation, {0 if sv is None else len(sv)} synthetic validation',flush=True)
    if a.check_only:return
    bundle=joblib.load(modelpath);assert bundle['arm']=='C';legacy=bundle['legacy'];frozen=a.out/'B750_frozen.joblib'
    if frozen.is_file():bm=joblib.load(frozen)
    else:
        # Keep exact pilot order and delta precision. Only the three estimators
        # used by the 66% classification fusion need refitting.
        print('Refitting original 750-image classification branch from cache',flush=True)
        md=c.stack_compact(matched);y=md['y'];F=md['F'].reshape(-1,md['F'].shape[-1]);active=md['c'].ravel()
        delta=[]
        for path in matched:
            with np.load(path,allow_pickle=False) as z:delta.append(z['delta'])
        rt=np.concatenate(delta);scale=np.maximum(np.percentile(rt,90,axis=0),.05)
        bm=dict(direct=p.clf(md['S'],y,a.jobs,a.trees),active=p.clf(F,active,a.jobs,a.trees),residual=p.reg(F,np.column_stack([np.eye(5)[active],np.clip(rt/scale,0,3)*.35]),a.jobs,a.trees))
        joblib.dump(bm,frozen,compress=3);del md,F,active,rt,delta;gc.collect()
    # Check reproducibility on development scans; do not use scores to select weights.
    ref=readzip(priorzip,'predictions.csv');r,metrics=classify(bm,legacy,dev,d,a.out,'challenge_dev');repro={}
    for branch,arm in [('original_geometry','legacy_geometry'),('physics_750','synthetic_equal'),('fusion_750','legacy_geometry_plus_new')]:
        x=r[r.branch==branch].set_index('scan_id').sort_index();y=ref[ref.arm==arm].set_index('scan_id').sort_index();assert x.index.equals(y.index) and np.array_equal(x.true,y.true)
        repro[branch]=dict(old_accuracy=float((y.true==y.prediction).mean()),refit_accuracy=float((x.true==x.prediction).mean()),prediction_agreement=float((x.prediction==y.prediction).mean()),max_probability_difference=float(np.max(abs(x[c.COLS].to_numpy()-y[c.COLS].to_numpy()))))
    print('Development reproduction:',json.dumps(repro,indent=2),flush=True)
    (a.out/'frozen_protocol.json').write_text(json.dumps(dict(classification='equal-weight 750 physics + original-geometry refit from saved C bundle',causal_geometry='saved C 2000-image model and frozen C alarm rule',no_validation_tuning=True,validation_note='Official labelled validation split; not blind test; may have been inspected in older experiments.',development_reproduction=repro,alarm_rule=bundle['rule']),indent=2));pd.DataFrame(metrics).to_csv(a.out/'comparison.csv',index=False);pack(a.out)
    # Official set is evaluated first; then optional 500-scan synthetic set.
    cache=a.combined/f'cache_{sig}_external';vpaths=c.project_paths(a,vd,vtruth,cache/'official')
    def run(paths,table,split):
        _,m=classify(bm,legacy,paths,table,a.out,split);z,_=c.evaluate(bundle['physics'],legacy,paths,table,split,'C',a,bundle['rule']);m+=z
        if split=='official_val':c.previous_onset(a,paths,table,split)
        metrics.extend(m);pd.DataFrame(metrics).to_csv(a.out/'comparison.csv',index=False);pack(a.out)
    run(vpaths,vd,'official_val')
    if sv is not None:
        sp=c.extract_old(sv,cache,a.jobs,'Synthetic validation');run(sp,sv,'synthetic_val')
    print(f'Complete: {a.out}/Final_Validation_Results.zip',flush=True)
if __name__=='__main__':main()
