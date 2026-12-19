#!/usr/bin/env python3
"""Incremental A/B/C comparison; same physics features as the noise pilot.
All synthetic training is independent of challenge development/validation.
Official evaluation is opt-in after choosing a model on development data.
"""
import argparse, hashlib, json, sys, zipfile, gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
import afm_physics_noise as p
import afm_geometry_corrected as g
import afm_line_detector as line
H=Path.home(); L=H/'AFM_Local'; ROOT=H/'Library/CloudStorage/OneDrive-TheUniversityofManchester/Hackathon2026/Project_Matched_Synthetic'
COLS=[f'p{i}' for i in range(5)]

def old_manifest(root,split):
    folder=root/split
    if not (folder/'manifest.csv').is_file():raise ValueError(f'Missing {folder}/manifest.csv')
    d=pd.read_csv(folder/'manifest.csv',dtype={'scan_id':str,'seed_surface':str})
    if 'split' in d: d=d[d.split.isin(['train'] if split=='train' else ['val','validation'])]
    d=d.copy(); d['label']=d.degradation_class.astype(int);d['onset']=d.onset_line.astype(int);d['group']=d.seed_surface.astype(str);d['source']=[str(folder/s/'scan.npz') for s in d.scan_id]
    expected=1250 if split=='train' else 500
    if len(d)!=expected or not d.scan_id.is_unique or set(d.label)!=set(range(5)):raise ValueError(f'{split}: expected {expected} unique scans, found {len(d)}')
    if not all(Path(s).is_file() for s in d.source):raise ValueError(f'Missing raw archives in {folder}')
    return d.reset_index(drop=True)

def raw_task(task):
    row,cache=task; src=Path(row['source']); st=src.stat();sig=hashlib.sha256(f'{src.resolve()}:{st.st_size}:{st.st_mtime_ns}'.encode()).hexdigest()[:20];dest=cache/(sig+'.npz')
    if dest.exists():return dest
    with threadpool_limits(limits=1):
        with np.load(src,allow_pickle=False) as z:t=z['height_trace'];r=z['height_retrace'];pitch=float(z['pixel_size_nm'])
        if t.shape!=(1024,1024) or r.shape!=t.shape or not np.isclose(pitch,float(row['pixel_size_nm'])):raise ValueError(f'Unexpected shape/pitch: {src}')
        c,T=g.synthetic_truth(src,row)
        if int(row['label'])==4:T[:,8]=(c==4)
        p.save(dest,t,r,pitch,int(row['label']),c,T)
    return dest

def extract_old(d,cache,jobs,name):
    cache.mkdir(parents=True,exist_ok=True); paths=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,q in enumerate(pool.map(raw_task,[(r,cache) for r in d.to_dict('records')]),1):
            paths.append(q)
            if i==1 or i%25==0 or i==len(d):print(f'{name} physics extraction {i}/{len(d)}',flush=True)
    return paths

def truth_for(path,split,n):
    d=pd.read_csv(path,dtype={'scan_id':str});d=d[d.split==split];out={}
    for sid,v in d.groupby('scan_id'):
        v=v.sort_values('scan_line');assert np.array_equal(v.scan_line,np.arange(1024)),sid
        out[sid]=(v.true_active_class.to_numpy(int),g.from_columns(v[g.CSV]))
    if len(out)!=n:raise ValueError(f'Expected {n} geometry records for {split}, got {len(out)}')
    return out

def project_paths(a,d,truth,cache):
    cache.mkdir(parents=True,exist_ok=True);paths=[]; tasks=[(r,truth[r['scan_id']],cache/('project_'+r['scan_id']+'.npz'),a.engine,a.downloads) for r in d.to_dict('records')]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,q in enumerate(pool.map(p.project_task,tasks),1):
            paths.append(q)
            if i==1 or i%25==0 or i==len(d):print(f'Challenge extraction {i}/{len(d)}',flush=True)
    return paths

def compact(path):
    with np.load(path,allow_pickle=False) as v:
        e=v['E'];x=v['X'];c=v['c'];T=v['T'];return dict(S=v['S'],F=np.column_stack([x[e],v['D']]).astype('f4'),c=c[e],T=T[e],delta=v['delta'].astype('f4'),y=int(v['y']),legacy=g.summary(x[::32]),legacy_T=g.final_targets(T[::32]))

def stack_compact(paths):
    first=compact(paths[0]);d={k:np.empty((len(paths),*np.asarray(v).shape),dtype=np.asarray(v).dtype) for k,v in first.items()}
    for i,q in enumerate(paths):
        v=first if i==0 else compact(q)
        for k in d:d[k][i]=v[k]
    return d

def legacy_fit(d,a):
    aa=argparse.Namespace(trees=32,jobs=a.jobs);y=d['y'];w=g.weights(np.repeat('synthetic',len(y)),y)
    return g.regressor(d['legacy'],np.column_stack([np.eye(5)[y],d['legacy_T']]),w,aa)

def fit(d,a,residual_d=None):
    # Same direct and conditional physics estimators as prior pilot. Training arrays
    # contain only completed 16-line windows, not all 1024 per-line features.
    y=d['y']; S=d['S'];F=d['F'].reshape(-1,d['F'].shape[-1]);c=d['c'].ravel();T=d['T'].reshape(-1,9)
    print(f'Fitting {len(y)} scans / {len(c)} causal windows',flush=True)
    m={'direct':p.clf(S,y,a.jobs,a.trees),'active':p.clf(F,c,a.jobs,a.trees),'geometry':{},'residual':None}
    for k,cols in [(1,[0]),(2,[0,1]),(3,[3,4,5,6,7])]:
        ix=c==k
        if ix.sum()>=5:m['geometry'][k]=(cols,p.reg(F[ix],T[ix][:,cols],a.jobs,a.trees))
    if residual_d is not None:
        fx=residual_d['F'].reshape(-1,F.shape[-1]);rt=residual_d['delta'].reshape(-1,2);ct=residual_d['c'].ravel();scale=np.maximum(np.percentile(rt,90,axis=0),.05)
        m['residual']=p.reg(fx,np.column_stack([np.eye(5)[ct],np.clip(rt/scale,0,3)*.35]),a.jobs,a.trees)
    return m

def concat(a,b):return {k:np.concatenate([a[k],b[k]],axis=0) for k in a}

def normalize(q):
    q=np.clip(q,0,1);return q/np.maximum(q.sum(axis=-1,keepdims=True),1e-6)

def infer(m,v,legacy=None):
    e=v['E'];x=v['X'];d=v['D'];f=np.column_stack([x[e],d]);q=p.probs(m['active'],f);idx=np.searchsorted(e,np.arange(len(x)),side='right')-1;ok=idx>=0;full=np.column_stack([x[ok],d[idx[ok]]]);pp=np.zeros((len(x),5));pp[:,0]=1;pp[ok]=p.probs(m['active'],full)
    if m['residual'] is not None:
        q=(q+normalize(m['residual'].predict(f)[:,:5]))/2;pp[ok]=(pp[ok]+normalize(m['residual'].predict(full)[:,:5]))/2
    u=np.r_[np.prod(1-np.clip(q[:,1:].sum(1),0,.999))**(1/len(q)),np.max(q[:,1:],axis=0)];u/=u.sum();direct=p.probs(m['direct'],v['S'][None,:])[0];prob=(direct+u)/2
    geo=np.zeros((len(e),9));geo[:,0]=2;geo[:,2]=q[:,3];geo[:,8]=q[:,4];cond=np.full((len(e),9),np.nan)
    for k,(cols,r) in m['geometry'].items():
        pred=np.asarray(r.predict(f)).reshape(len(f),len(cols))
        if k==1:geo[:,0]+=q[:,1]*(pred[:,0]-2);cond[:,0]=pred[:,0]
        elif k==2:geo[:,0]+=q[:,2]*(pred[:,0]-2);geo[:,1]=pred[:,1];cond[:,1]=pred[:,1]
        else:geo[:,cols]=pred;cond[:,cols]=pred
    if legacy is None:return prob,prob,pp,geo,cond
    old=normalize(legacy.predict(g.summary(x[::32])[None,:])[:,:5])[0]
    return prob,(prob+old)/2,pp,geo,cond

def evaluate(m,legacy,paths,d,name,arm,a,rule=None):
    records=[];probs=[];geom=[];line_rows=[];all_y=d.label.to_numpy(int);all_on=d.onset.to_numpy(int)
    for i,path in enumerate(paths):
        v=p.load(path);q,fused,pp,geo,cond=infer(m,v,legacy);sid=d.scan_id.iloc[i]; assert int(v['y'])==all_y[i]
        probs.append(pp[:,1:].sum(1));e=v['E'];t=v['T'][e];c=v['c'][e]
        for j,z in enumerate(e):geom.append(dict(scan_id=sid,line=int(z),true_class=int(c[j]),**{f'true_{k}':t[j,k] for k in range(9)},**{f'pred_{k}':geo[j,k] for k in range(9)}))
        for tag,z in [('physics',q),('fusion',fused)]:records.append(dict(scan_id=sid,true=all_y[i],prediction=int(z.argmax()),branch=tag,**{f'p{k}':z[k] for k in range(5)}))
        for j in range(len(pp)):line_rows.append((sid,j,int(v['c'][j]>0),float(1-pp[j,0])))
        if (i+1)%50==0:print(f'{arm} {name}: predicted {i+1}/{len(paths)}',flush=True)
    P=np.stack(probs); stem=a.out/f'{arm}_{name}';R=pd.DataFrame(records);R.to_csv(str(stem)+'_predictions.csv',index=False);gd=pd.DataFrame(geom);gd.to_csv(str(stem)+'_geometry.csv.gz',index=False);lr=pd.DataFrame(line_rows,columns=['scan_id','line','true','prob']);lr.to_csv(str(stem)+'_line_probabilities.csv.gz',index=False)
    metrics=[]
    for tag,rr in R.groupby('branch'):
        cm=confusion_matrix(rr.true,rr.prediction,labels=range(5));pd.DataFrame(cm).to_csv(str(stem)+'_'+tag+'_confusion.csv',index=False);metrics.append(dict(arm=arm,split=name,branch=tag,accuracy=float((rr.true==rr.prediction).mean()),binary_accuracy=float(((rr.true>0)==(rr.prediction>0)).mean()),macro_f1=f1_score(rr.true,rr.prediction,average='macro'),**{f'recall_{j}':float(cm[j,j]/max(1,cm[j].sum())) for j in range(5)}))
    alarms=np.full(len(d),-1,int);rules=[]
    if rule is None:
        # Synthetic model never sees challenge data; only the alarm threshold is calibrated on the other folds.
        for fold,(tr,te) in enumerate(g.split(d,np.arange(len(d)),3,61),1):
            r=line.calibrate(P[tr],all_y[tr],all_on[tr],.1);alarms[te]=line.alarm(P[te],r);rules.append(r)
        deployment=line.calibrate(P,all_y,all_on,.1)
    else:alarms=line.alarm(P,rule);deployment=rule
    onset=pd.DataFrame(dict(scan_id=d.scan_id,label=all_y,onset=all_on,alarm=alarms));onset.to_csv(str(stem)+'_onset.csv',index=False);st=line.stats(all_y,all_on,alarms);st.update(arm=arm,split=name,line_auc=roc_auc_score(lr.true,lr.prob),line_accuracy=float((lr.true==(lr.prob>=.5)).mean()),line_balanced_accuracy=balanced_accuracy_score(lr.true,lr.prob>=.5),alarm_binary_accuracy=float(((all_y>0)==(alarms>=0)).mean()),calibration_rules=rules,deployment_rule=deployment);(Path(str(stem)+'_onset_metrics.json')).write_text(json.dumps(st,indent=2))
    gm=[]
    for k,cl in [(0,[1,2]),(1,[2]),(3,[3]),(6,[3]),(7,[3])]:
        z=gd[gd.true_class.isin(cl)];gm.append(dict(parameter=g.G[k],n=len(z),mae=float(np.mean(abs(z[f'true_{k}']-z[f'pred_{k}'])))))
    z=gd[gd.true_class==3];angle=np.angle(np.exp(1j*(np.arctan2(z.true_5,z.true_4)-np.arctan2(z.pred_5,z.pred_4))));gm.append(dict(parameter='axis_angle_deg_mod180',n=len(z),mae=float(np.mean(abs(angle))*90/np.pi)));pd.DataFrame(gm).to_csv(str(stem)+'_geometry_metrics.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False),flush=True);return metrics,deployment

def previous_onset(a,paths,d,name):
    # Use saved held-out predictions on development; deployed old model only on unseen sets.
    root=L/'AFM_Line_Augmented_Surviving'; y=d.label.to_numpy(int);on=d.onset.to_numpy(int)
    if name=='challenge_dev':
        op=root/'onset_predictions.csv'; pp=root/'line_probabilities.csv'
        if not op.is_file() or not pp.is_file():print('Previous causal OOF files absent; no baseline recomputed',flush=True);return
        o=pd.read_csv(op).set_index('scan_id').loc[d.scan_id];assert np.array_equal(o.true,y) and np.array_equal(o.onset,on)
        prior=pd.read_csv(pp);prior=prior.pivot(index='scan_id',columns='line',values='damage_probability').loc[d.scan_id];P=prior.to_numpy();alarms=o.alarm.to_numpy(int)
    elif name=='official_val':
        mp=root/'line_augmented_model.joblib'
        if not mp.is_file():print('Previous deployed causal model absent; official baseline unavailable',flush=True);return
        b=joblib.load(mp);m=b['model'];P=np.stack([line.predict(m,p.load(q)['X'][None,:],a.jobs)[0] for q in paths]);alarms=line.alarm(P,b['rule'])
    else:return
    Y=np.stack([p.load(q)['c']>0 for q in paths]);assert P.shape==Y.shape
    st=line.stats(y,on,alarms);st.update(line_auc=roc_auc_score(Y.ravel(),P.ravel()),line_accuracy=float((Y==(P>=.5)).mean()),alarm_binary_accuracy=float(((y>0)==(alarms>=0)).mean()));(a.out/f'legacy_onset_{name}_metrics.json').write_text(json.dumps(st,indent=2));pd.DataFrame(dict(scan_id=d.scan_id,label=y,onset=on,alarm=alarms)).to_csv(a.out/f'legacy_onset_{name}.csv',index=False);pd.DataFrame(dict(scan_id=np.repeat(d.scan_id.to_numpy(),P.shape[1]),line=np.tile(np.arange(P.shape[1]),len(d)),true=Y.ravel().astype(int),prob=P.ravel())).to_csv(a.out/f'legacy_onset_{name}_line_probabilities.csv.gz',index=False);print('Previous causal baseline:',st,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--synthetic',type=Path,default=ROOT);ap.add_argument('--matched',type=Path,default=L/'AFM_Physics_Noise_50');ap.add_argument('--out',type=Path,default=L/'AFM_Physics_Combined');ap.add_argument('--v7',type=Path,default=L/'V7_350');ap.add_argument('--base',type=Path,default=L/'V51_Benchmark');ap.add_argument('--engine',type=Path,default=H/'Downloads/AFM_V51');ap.add_argument('--downloads',type=Path,default=H/'Downloads');ap.add_argument('--geometry',type=Path);ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--trees',type=int,default=48);ap.add_argument('--groups',type=int,default=50);ap.add_argument('--arms',nargs='+',choices=['A','B','C'],default=['A','B','C']);ap.add_argument('--check-only',action='store_true');ap.add_argument('--skip-synthetic-val',action='store_true');ap.add_argument('--official-arm',choices=['A','B','C']);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.downloads/'V6_Research_Prototype'));sys.path.insert(0,str(Path.cwd()));line.init(a.engine,a.downloads)
    gt=g.find_truth(a);d=pd.read_csv(a.v7/'selected_scans.csv',dtype={'scan_id':str,'group':str});d=d[(d.dataset=='project')&(d.split=='train')].reset_index(drop=True);assert len(d)==150 and d.scan_id.is_unique
    truth=truth_for(gt,'train',150);old=old_manifest(a.synthetic,'train');val=None
    if not a.skip_synthetic_val and not a.official_arm:
        split='val' if (a.synthetic/'val'/'manifest.csv').exists() else 'validation';val=old_manifest(a.synthetic,split);assert not set(old.group)&set(val.group),'Synthetic surface overlap between training and validation'
    sig=hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest()[:10];cache=a.out/f'cache_{sig}_external';mc=a.matched/f'cache_{sig}_1024_1.0_5.0';assert mc.is_dir(),f'Matched cache not found: {mc}'
    matched=[mc/f'g{i:04d}_c{k}_n{j}.npz' for i in range(a.groups) for k in range(5) for j in range(3)];missing=[q for q in matched if not q.is_file()];assert not missing,f'Matched run incomplete: {len(missing)} files missing (first {missing[:1]})'
    print(f'Preflight: old {len(old)}, matched {len(matched)}, challenge train {len(d)}, synthetic val {0 if val is None else len(val)}',flush=True)
    if a.check_only:return
    if a.official_arm:
        modelpath=a.out/f'{a.official_arm}_models.joblib';assert modelpath.is_file(),'Run development comparison first; official mode only loads frozen models'
        settings=json.loads((a.base/'settings.json').read_text());rows=line.READER.load_manifest(a.synthetic,Path(settings['project']),Path(settings['labels']));vd=pd.DataFrame(rows);vd=vd[(vd.dataset=='project')&vd.split.isin(['val','validation'])].reset_index(drop=True);assert len(vd)==50 and vd.scan_id.is_unique and not set(d.scan_id)&set(vd.scan_id)
        vtruth=truth_for(gt,'val',50);vpaths=project_paths(a,vd,vtruth,cache/'official');bundle=joblib.load(modelpath);assert bundle['arm']==a.official_arm;z,_=evaluate(bundle['physics'],bundle['legacy'],vpaths,vd,'official_val',a.official_arm,a,bundle['rule']);pd.DataFrame(z).to_csv(a.out/'official_comparison.csv',index=False);previous_onset(a,vpaths,vd,'official_val');pack(a);return
    # Existing challenge features reused exactly; no challenge geometry enters synthetic model fitting.
    project=project_paths(a,d,truth,mc);previous_onset(a,project,d,'challenge_dev');oldpaths=extract_old(old,cache,a.jobs,'Old train');od=stack_compact(oldpaths);legacy=legacy_fit(od,a);print('Legacy geometry model refitted (32 trees)',flush=True);md=stack_compact(matched)
    metrics=[];vpaths=None
    for arm in a.arms:
        print(f'ARM {arm}',flush=True);tr=od if arm=='A' else md if arm=='B' else concat(od,md);m=fit(tr,a,None if arm=='A' else md)
        z,rule=evaluate(m,legacy,project,d,'challenge_dev',arm,a);metrics+=z;joblib.dump(dict(arm=arm,physics=m,legacy=legacy,rule=rule),a.out/f'{arm}_models.joblib',compress=3)
        pd.DataFrame(metrics).to_csv(a.out/'comparison.csv',index=False);pack(a)
        if val is not None:
            if vpaths is None:vpaths=extract_old(val,cache,a.jobs,'Old validation')
            z,_=evaluate(m,legacy,vpaths,val,'synthetic_val',arm,a,rule);metrics+=z
        pd.DataFrame(metrics).to_csv(a.out/'comparison.csv',index=False);pack(a);del m,tr;gc.collect()
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)

def pack(a):
    with zipfile.ZipFile(a.out/'Combined_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.is_file() and f.name!='Combined_Results.zip' and f.suffix in ('.csv','.gz','.json'):z.write(f,f.name)

if __name__=='__main__':main()
