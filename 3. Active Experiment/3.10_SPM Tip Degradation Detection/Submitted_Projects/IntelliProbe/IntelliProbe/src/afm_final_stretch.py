#!/usr/bin/env python3
"""Final-stretch physics-cache retraining. No validation labels enter fitting/selection.
This is a batch replay evaluation; the local state probabilities are causal at the
16-line update rate, but final classification uses the complete scan. Not an
organizer streaming adapter. Run on the Mac that holds the physics caches.
"""
import argparse, hashlib, json, re, zipfile, time, gc
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits
H=Path.home(); L=H/'AFM_Local'; P=[f'p{i}' for i in range(5)]
ROOT=H/'Library/CloudStorage/OneDrive-TheUniversityofManchester/Hackathon2026/Project_Matched_Synthetic'
EPS=1e-6

def log(*x): print(*x,flush=True)
def readzip(path,name):
    with zipfile.ZipFile(path) as z,z.open(name) as f:return pd.read_csv(f,compression='gzip' if name.endswith('.gz') else None)
def prob(m,x):
    q=np.zeros((len(x),5),dtype='f4');q[:,np.asarray(m.classes_,int)]=m.predict_proba(x);return q

def paths(a):
    mroot=a.local/'AFM_Physics_Noise_50'; croot=a.local/'AFM_Physics_Combined'
    candidates=[d for d in mroot.glob('cache_*_1024_*') if len(list(d.glob('g*_c*_n*.npz')))==750 and len(list(d.glob('project_*.npz')))==150]
    if len(candidates)!=1:raise RuntimeError(f'Expected exactly one complete 750-image cache under {mroot}; found {candidates}')
    mc=candidates[0];sig=mc.name.split('_')[1];ec=croot/f'cache_{sig}_external'
    old=pd.read_csv(a.synthetic/'train'/'manifest.csv',dtype={'seed_surface':str,'scan_id':str})
    if 'split' in old:old=old[old.split=='train']
    assert len(old)==1250 and old.scan_id.is_unique,'Original training manifest must contain 1250 scans'
    train=[]
    for r in old.to_dict('records'):
        src=a.synthetic/'train'/r['scan_id']/'scan.npz';st=src.stat();s=hashlib.sha256(f'{src.resolve()}:{st.st_size}:{st.st_mtime_ns}'.encode()).hexdigest()[:20]
        f=ec/(s+'.npz');train.append((f,'old:'+str(r['seed_surface']),int(r['degradation_class'])))
    for f in sorted(mc.glob('g*_c*_n*.npz')):
        match=re.fullmatch(r'g(\d+)_c(\d+)_n(\d+)',f.stem);assert match
        train.append((f,'matched:'+match[1],int(match[2])))
    assert len(train)==2000
    if a.extra_groups and not a.check_only:
        # Optional extra matched surfaces, with distinct seeds. Existing extractor
        # and simulator are imported only when generation is explicitly requested.
        import afm_physics_noise as phy
        from concurrent.futures import ProcessPoolExecutor
        dest=a.out/'additional_cache';dest.mkdir(exist_ok=True)
        rng=np.random.default_rng(7121);tasks=[(1000+i,1024,float(rng.choice([1.,5.])),dest,[0,1,2]) for i in range(a.extra_groups)]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for i,fs in enumerate(pool.map(phy.sim_group,tasks),1):
                log('Additional matched surface',i,'/',len(tasks));train += [(f,'extra:'+str(i),int(f.stem.split('_')[1][1:])) for f in fs]
    ref=readzip(mroot/'Physics_Noise_Results.zip','predictions.csv');ref=ref[ref.arm=='legacy_geometry_plus_new'].sort_values('scan_id').reset_index(drop=True)
    cv0=readzip(croot/'Combined_Results.zip','C_challenge_dev_predictions.csv');cv=cv0[cv0.branch=='physics'].set_index('scan_id').loc[ref.scan_id].reset_index();cf=cv0[cv0.branch=='fusion'].set_index('scan_id').loc[ref.scan_id].reset_index()
    vz=a.local/'AFM_Final_Validation'/'Final_Validation_Results.zip'
    val0=readzip(vz,'C_official_val_predictions.csv');val=val0[val0.branch=='physics'].sort_values('scan_id').reset_index(drop=True);vf=val0[val0.branch=='fusion'].set_index('scan_id').loc[val.scan_id].reset_index()
    vm=readzip(vz,'official_val_750_predictions.csv');vm=vm[vm.branch=='fusion_750'].set_index('scan_id').loc[val.scan_id].reset_index()
    assert len(ref)==150 and len(val)==50 and ref.scan_id.is_unique and val.scan_id.is_unique and not set(ref.scan_id)&set(val.scan_id)
    assert np.array_equal(ref.true,cv.true) and np.array_equal(ref.true,cf.true) and np.array_equal(val.true,vm.true) and np.array_equal(val.true,vf.true)
    dev=[(mc/('project_'+r.scan_id+'.npz'),'dev:'+r.scan_id,int(r.true)) for r in ref.itertuples()]
    valid=[(ec/'official'/('project_'+r.scan_id+'.npz'),'val:'+r.scan_id,int(r.true)) for r in val.itertuples()]
    missing=[str(f) for f,_,_ in train+dev+valid if not f.is_file()]
    if missing:raise FileNotFoundError(f'{len(missing)} required cache files missing; first: {missing[:5]}. Preserve cache paths and source file timestamps.')
    return train,dev,valid,ref,cv,cf,val,vm,vf

def load(items):
    # Read compact features only. X is stored at all 1024 lines but sampled here
    # at the causal physics window ends. No true tip geometry in inference features.
    F=S=C=Y=G=E=None; groups=[]
    for i,(f,gr,label) in enumerate(items):
        with np.load(f,allow_pickle=False) as z:
            e=z['E']; x=np.column_stack([z['X'][e],z['D']]).astype('f4');s=z['S'].astype('f4');c=z['c'][e]; y=int(z['y']); assert y==label and np.isfinite(x).all() and np.isfinite(s).all()
            if F is None:
                F=np.empty((len(items),*x.shape),'f4');S=np.empty((len(items),len(s)),'f4');C=np.empty((len(items),len(e)),'i1');Y=np.empty(len(items),'i1');E=e.copy()
            assert np.array_equal(e,E)
            F[i]=x;S[i]=s;C[i]=c;Y[i]=y;groups.append(gr)
        if (i+1)%250==0 or i+1==len(items):log('Loaded cache',i+1,'/',len(items))
    return dict(F=F,S=S,C=C,Y=Y,G=np.asarray(groups),E=E)

def balanced(y,scan=None):
    y=np.asarray(y,int);w=np.ones(len(y))
    if scan is not None:
        # Equal total weight per scan and active state: late events are not
        # overwhelmed by long healthy prefixes.
        key=scan*5+y;cnt=np.bincount(key);w=1/cnt[key]
    totals=np.bincount(y,weights=w,minlength=5);w/=np.maximum(totals[y],EPS)
    return w/w.mean()

def fit_boost(X,y,w,a,tag):
    # Feature screening is fitted on training only; nonlinear boosting acts on
    # selected physics measurements, not thousands of weak noisy dimensions.
    rng=np.random.default_rng(61);idx=rng.choice(len(y),min(len(y),a.screen_rows),replace=False)
    forest=ExtraTreesClassifier(n_estimators=a.screen_trees,min_samples_leaf=3,max_features='sqrt',n_jobs=a.jobs,random_state=61).fit(X[idx],y[idx],sample_weight=w[idx]);sel=np.argsort(forest.feature_importances_)[-min(a.features,X.shape[1]):];sel.sort()
    with threadpool_limits(limits=a.jobs):
        boost=HistGradientBoostingClassifier(max_iter=a.iterations,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=2,learning_rate=.075,early_stopping=False,random_state=61).fit(X[:,sel],y,sample_weight=w)
    log('Fitted',tag,'on',len(y),'rows;',len(sel),'selected features');return forest,boost,sel

def boost_prob(m,x,a):
    with threadpool_limits(limits=a.jobs):return .35*prob(m[0],x)+.65*prob(m[1],x[:,m[2]])

def fit_active(d,ids,a):
    f=d['F'][ids];c=d['C'][ids];n,k=c.shape; y=c.ravel().astype(int)
    # Equal weight for scan/state; downweight first two mixed-state windows,
    # but do not remove them, so subtle onset is still represented.
    w=balanced(y,np.repeat(np.arange(n),k));change=(c!=np.c_[c[:,:1],c[:,:-1]]);mixed=change.copy();mixed[:,1:]|=change[:,:-1];w[mixed.ravel()]*=.5
    return fit_boost(f.reshape(-1,f.shape[-1]),y,w,a,'local state')

def active_probs(m,d,a):
    f=d['F'];return boost_prob(m,f.reshape(-1,f.shape[-1]),a).reshape(*f.shape[:2],5)

def sequence_features(q):
    """Single irreversible degradation hypothesis: compare healthy prefix and
    one mechanism suffix. Every output row uses only the provided prefix.
    For scan classification use complete prefix. No true onset supplied."""
    q=np.clip(q.astype('f8'),EPS,1);n,k,_=q.shape; lg=np.log(q);od=lg[:,:,1:]-lg[:,:,:1]
    # candidate change point: sustained log odds of mechanism versus healthy.
    # Normalize by sqrt(duration), with small penalty for very short events.
    su=np.cumsum(od[:,::-1,:],axis=1)[:,::-1,:];duration=np.arange(k,0,-1)[None,:,None]; score=su/np.sqrt(duration)-.35/np.sqrt(duration)
    cp=score.argmax(1);best=score.max(1);loc=cp/max(1,k-1);after=np.arange(k)[None,:,None]>=cp[:,None,:];post=(q[:,:,1:]*after).sum(1)/after.sum(1)
    # Independent pooling from early, late, max, top-k and consecutive-run evidence.
    tail=max(1,k//4);top=max(1,k//8);prefix=q[:,:max(1,k//8)].mean(1);last=q[:,-tail:].mean(1)
    d=1-q[:,:,0];dd=np.diff(q,axis=1);jump=np.max(abs(dd),axis=1) if k>1 else np.zeros((n,5));
    return np.c_[prefix,last,last-prefix,q.mean(1),q.max(1),np.sort(q,axis=1)[:,-top:].mean(1),q.std(1),jump,best,loc,post,d.max(1),d[:,-tail:].mean(1),(d>.5).mean(1)].astype('f4')

def fit_head(x,y):
    # Small classifier fitted on out-of-fold synthetic local probabilities.
    m=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=1500,class_weight='balanced',random_state=61)).fit(x,y)
    g=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=1500,class_weight='balanced',random_state=61)).fit(x,y>0)
    h=make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=1500,class_weight='balanced',random_state=61)).fit(x[y>0],y[y>0]);return m,g,h

def head_probs(m,x):
    q=prob(m[0],x);d=m[1].predict_proba(x)[:,1];u=np.c_[1-d,d[:,None]*m[2].predict_proba(x)];return q,u.astype('f4')

def fit_all(d,a):
    y=d['Y'];oof=np.zeros((*d['C'].shape,5),'f4');split=StratifiedGroupKFold(3,shuffle=True,random_state=61)
    for i,(tr,te) in enumerate(split.split(d['S'],y,d['G']),1):
        assert not set(d['G'][tr])&set(d['G'][te]);log('Synthetic group fold',i,'/3');m=fit_active(d,tr,a);f=d['F'][te];oof[te]=boost_prob(m,f.reshape(-1,f.shape[-1]),a).reshape(*f.shape[:2],5);del m;gc.collect()
    heads=fit_head(sequence_features(oof),y);m=fit_active(d,np.arange(len(y)),a);direct=fit_boost(d['S'],y,balanced(y),a,'whole scan')
    return dict(active=m,head=heads,direct=direct,window_end=d['E'])

def infer(m,d,a):
    q=active_probs(m['active'],d,a);s,h=head_probs(m['head'],sequence_features(q));direct=boost_prob(m['direct'],d['S'],a);return dict(local=q,sequence=s,hierarchy=h,direct=direct,new=(direct+s+h)/3)

def arms(r,baseC,baseM,baseF):
    base=(baseC+baseM+baseF)/3;new=r['new'];out={'C2000':baseC,'M750':baseM,'C2000_fusion':baseF,'old_mean':base,'new_direct':r['direct'],'new_sequence':r['sequence'],'new_hierarchy':r['hierarchy'],'new_joint':new}
    # Fixed small search, no validation selection. Prefer low-risk interpolation.
    for k,b in [('C',baseC),('M',baseM),('mean',base)]:
        for w in (.15,.35,.60):out[f'{k}_new{int(w*100)}']=(1-w)*b+w*new
    return out

def meta_features(r,C):
    z=np.column_stack([np.log(np.clip(C[k],EPS,1)) for k in ('C2000','M750','C2000_fusion','new_direct','new_sequence','new_hierarchy')]);return np.c_[z,sequence_features(r['local'])]

def meta_fit(x,y):
    # Reuse regularized hierarchical formulation, now with the new local model.
    return fit_head(x,y)

def meta_add(C,x,model):
    p,h=head_probs(model,x);b=C['old_mean'];return dict(C,meta25=.75*b+.25*p,meta50=.5*b+.5*p,hier25=.75*b+.25*h,hier50=.5*b+.5*h)

def slice_arms(C,idx):return {k:p[idx] for k,p in C.items()}

def select(candidates,y):return max(candidates,key=lambda k:(np.mean(candidates[k].argmax(1)==y),f1_score(y,candidates[k].argmax(1),average='macro')))

def evaluate(tag,d,r,candidates,selected,ids,out):
    rows=[];pr=pd.DataFrame({'scan_id':ids,'true':d['Y']})
    for name,p in candidates.items():
        pred=p.argmax(1);cm=confusion_matrix(d['Y'],pred,labels=range(5));rows.append(dict(split=tag,model=name,selected=name==selected,accuracy=float(np.mean(pred==d['Y'])),binary=float(np.mean((pred>0)==(d['Y']>0))),macro_f1=f1_score(d['Y'],pred,average='macro'),**{f'recall{k}':cm[k,k]/max(1,cm[k].sum()) for k in range(5)}));pr[name]=pred
        if name==selected:
            for k in range(5):pr[f'p{k}']=p[:,k]
            pd.DataFrame(cm).to_csv(out/f'{tag}_selected_confusion.csv',index=False)
    pr.to_csv(out/f'{tag}_predictions.csv',index=False)
    # No interpolation using a future window. First 15 lines have no local
    # evidence yet; after that hold the last completed window probability.
    end=d['E'];n=int(end[-1])+1;idx=np.searchsorted(end,np.arange(n),side='right')-1;P0=np.zeros((len(ids),n),'f4');ok=idx>=0;P0[:,ok]=1-r['local'][:,idx[ok],0]
    pd.DataFrame({'scan_id':np.repeat(np.asarray(ids),n),'line':np.tile(np.arange(n),len(ids)),'prob':P0.ravel()}).to_csv(out/f'{tag}_local_line_probabilities.csv.gz',index=False)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local',type=Path,default=L);p.add_argument('--synthetic',type=Path,default=ROOT);p.add_argument('--out',type=Path,default=L/'AFM_Final_Stretch');p.add_argument('--jobs',type=int,default=4);p.add_argument('--features',type=int,default=96);p.add_argument('--screen-rows',type=int,default=40000);p.add_argument('--screen-trees',type=int,default=64);p.add_argument('--iterations',type=int,default=120);p.add_argument('--extra-groups',type=int,default=0);p.add_argument('--check-only',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);t=time.monotonic();tr,de,va,ref,cv,cf,val,vm,vf=paths(a);log('Preflight:',len(tr),'synthetic train;',len(de),'development;',len(va),'labelled validation.');
    if a.check_only:
        log('Cache and manifest preflight passed. Optional extra groups requested:',a.extra_groups);return
    d=load(tr);m=fit_all(d,a);joblib.dump(m,a.out/'stretch_models.joblib',compress=3);del d;gc.collect()
    d=load(de);r=infer(m,d,a);base=arms(r,cv[P].to_numpy(),ref[P].to_numpy(),cf[P].to_numpy());y=d['Y'];fold=ref.fold.to_numpy();x=meta_features(r,base);cross=np.zeros((len(y),5));chosen=[];C={k:p.copy() for k,p in base.items()};meta_names=('meta25','meta50','hier25','hier50');C.update({k:np.zeros((len(y),5)) for k in meta_names})
    # Nested calibration: inner predictions select the arm, outer fold is never
    # used to fit the meta-model or choose its weight. Synthetic models are fixed.
    for k in np.unique(fold):
        te=fold==k;tr=~te;local=slice_arms(base,tr);local.update({k0:np.zeros((int(tr.sum()),5)) for k0 in meta_names});xf=x[tr];yf=y[tr];ff=fold[tr]
        for j in np.unique(ff):
            v=ff==j;mm=meta_fit(xf[~v],yf[~v]);tmp=meta_add(slice_arms(base,tr),xf,mm)
            for name in meta_names:local[name][v]=tmp[name][v]
        win=select(local,yf);mm=meta_fit(x[tr],y[tr]);tmp=meta_add(base,x,mm)
        for name in meta_names:C[name][te]=tmp[name][te]
        cross[te]=tmp[win][te];chosen.append(str(win))
    winner=select(C,y);C['crossfit_selection']=cross;log('Frozen selected model:',winner,'; nested crossfit accuracy:',np.mean(cross.argmax(1)==y));rows=evaluate('development',d,r,C,winner,ref.scan_id,a.out)
    m['meta']=meta_fit(x,y);m['selected']=winner;joblib.dump(m,a.out/'stretch_models.joblib',compress=3);del d,r,C,base,x;gc.collect()
    (a.out/'selection.json').write_text(json.dumps({'selected':winner,'crossfit_choices':chosen,'validation':'previously inspected labelled split, not blind','note':'Full-image classification; local probabilities causal at completed window update; no official alarm or streaming adapter yet. Selection uses development only.'},indent=2))
    d=load(va);r=infer(m,d,a);base=arms(r,val[P].to_numpy(),vm[P].to_numpy(),vf[P].to_numpy());rows+=evaluate('official_val',d,r,meta_add(base,meta_features(r,base),m['meta']),winner,val.scan_id,a.out);df=pd.DataFrame(rows);df.to_csv(a.out/'metrics.csv',index=False);log(df.to_string(index=False));log('Elapsed seconds',round(time.monotonic()-t))
    with zipfile.ZipFile(a.out/'Final_Stretch_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.is_file() and f.suffix in ('.csv','.gz','.json'):z.write(f,f.name)
    log('Complete:',a.out/'Final_Stretch_Results.zip')
if __name__=='__main__':main()
