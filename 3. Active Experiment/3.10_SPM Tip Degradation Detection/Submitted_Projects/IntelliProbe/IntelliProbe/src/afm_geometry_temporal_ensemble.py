#!/usr/bin/env python3
"""Geometry-supervised temporal ensemble for the existing AFM physics caches.
Training only on synthetic scans (surface-group cross-fitting for sequence heads).
Fusion selection uses the labelled development set; validation never enters fit.
Full-image mechanism classification; local probabilities are prefix-causal at
completed 16-line windows. Not an organizer blind-submit adapter.
Place beside afm_final_stretch.py and afm_physics_noise.py.
"""
import argparse, gc, hashlib, importlib.util, json, time, re, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits
import afm_final_stretch as old
P=old.P; H=Path.home(); L=H/'AFM_Local'; EPS=1e-6
# Physical scale factors, not fitted from challenge geometry. Axial orientation
# encoded as cos(2 theta), sin(2 theta); inactive targets are zero except radius.
SCALE=np.array([40,20,1,40,1,1,3,6,1],dtype='f4')

def log(*s):print(*s,flush=True)

def varied_group(task):
    """New matched group, separate seeds, independently chosen feature scale,
    height and pitch. Same underlying sample and noise draws across conditions."""
    import afm_physics_noise as phy
    group,p,folder=task; n=1024
    rng=np.random.default_rng(910000+group); seed=910000+group
    shape=phy.SURF[group%len(phy.SURF)]; lateral=float(np.exp(rng.uniform(np.log(.75),np.log(1.5))));height=float(np.exp(rng.uniform(np.log(.65),np.log(1.6))))
    paths=[folder/f'g{group:04d}_c{k}_n{m}.npz' for k in range(5) for m in range(3)]
    design=dict(group=group,pitch=p,shape=shape,lateral_scale=lateral,height_scale=height,seed=seed,events=[])
    if all(f.is_file() for f in paths) and (folder/f'g{group:04d}.json').exists():return paths
    with threadpool_limits(limits=1):
        z=phy.hard_surface(shape,n,p/lateral,seed)*height
        clean=phy.twin.dilate_rows(z,[phy.tips.TipState()]*n,p)
        e=np.arange(15,n,16)
        for k,kind in enumerate(phy.KINDS):
            schedule,meta=phy.tips.sample_tip_schedule(kind,seed=int(rng.integers(2**31)),pixel_size_nm=p,n_lines=n)
            onset=int(meta['onset_line']);design['events'].append(meta)
            ideal=clean if k==0 else phy.twin.dilate_rows(z,schedule,p)+np.array([s.z_offset_nm for s in schedule])[:,None]
            c=np.where((np.arange(n)>=onset)&(k>0),k,0);T=phy.targets(schedule);d=ideal-clean
            R=np.array([[np.mean(abs(d[max(0,i-63):i+1])),np.sqrt(np.mean(d[max(0,i-63):i+1]**2))] for i in e])
            for m in range(3):
                f=folder/f'g{group:04d}_c{k}_n{m}.npz'
                if not f.exists():
                    t,r=phy.add_artifacts(ideal,p,seed+991,m);phy.save(f,t,r,p,k,c,T,R)
    (folder/f'g{group:04d}.json').write_text(json.dumps(design,indent=2))
    return paths

def get_paths(a):
    # Reuse previous verified preflight, not its generation path.
    import types
    aa=types.SimpleNamespace(local=a.local,synthetic=a.synthetic,out=a.out,extra_groups=0,check_only=True,jobs=a.jobs)
    tr,de,va,ref,cv,cf,val,vm,vf=old.paths(aa)
    ec=a.extra_cache or a.local/'AFM_Final_Stretch_2750'/'additional_cache'
    extra=[]
    if ec.is_dir():
        groups={}
        for f in sorted(ec.glob('g*_c*_n*.npz')):
            m=re.fullmatch(r'g(\d+)_c([0-4])_n([0-2])',f.stem)
            if m:groups.setdefault(m[1],[]).append((f,'expanded:'+m[1],int(m[2])))
        for g,items in sorted(groups.items()):
            if len(items)!=15:raise ValueError(f'Incomplete cached surface {g}: {len(items)}/15')
            extra+=items
    if len(extra)!=750 and not a.allow_base_only:raise FileNotFoundError(f'Expected 750 completed expansion caches in {ec}, found {len(extra)}. Use --extra-cache or --allow-base-only.')
    tr+=extra
    if a.new_groups and not a.check_only:
        # Independent seeds and four independently assigned pitches. Fixed design
        # per seed keeps cache resumable; never regenerate existing complete groups.
        folder=a.out/'varied_cache';folder.mkdir(exist_ok=True)
        rng=np.random.default_rng(770039);tasks=[(2000+i,float(rng.choice([1.,2.,3.,5.])),folder) for i in range(a.new_groups)]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for i,files in enumerate(pool.map(varied_group,tasks),1):
                log('New diverse group',i,'/',len(tasks));tr += [(f,'varied:'+f.stem.split('_')[0],int(f.stem.split('_')[1][1:])) for f in files]
    return tr,de,va,ref,cv,cf,val,vm,vf

def load(items):
    # Read only completed-window physics features; geometry and ideal residual
    # are targets, NEVER appended to input measurements.
    F=T=C=Y=R=E=CF=None;groups=[];paired=[];pitch=[]
    for i,(f,g,y) in enumerate(items):
        with np.load(f,allow_pickle=False) as z:
            e=z['E'];x=np.column_stack([z['X'][e],z['D']]).astype('f4');cf=z['c'];c=cf[e];t=z['T'][e];r=z['delta'];p=float(z['p']);assert int(z['y'])==y
            assert np.isfinite(x).all() and np.isfinite(t).all() and np.isfinite(r).all()
            if F is None:
                F=np.empty((len(items),*x.shape),'f4');T=np.empty((len(items),len(e),9),'f4');C=np.empty((len(items),len(e)),'i1');Y=np.empty(len(items),'i1');R=np.empty((len(items),len(e),2),'f4');CF=np.empty((len(items),len(cf)),'i1');E=e.copy()
            assert np.array_equal(E,e) and t.shape==(len(e),9) and r.shape==(len(e),2)
            F[i]=x;T[i]=t;C[i]=c;Y[i]=y;R[i]=r;CF[i]=cf;groups.append(g);paired.append(g.startswith(('matched:','expanded:','varied:')));pitch.append(p)
        if (i+1)%250==0 or i+1==len(items):log('Loaded',i+1,'/',len(items),'physics caches')
    return dict(F=F,T=T,C=C,CF=CF,Y=Y,R=R,E=E,G=np.array(groups),paired=np.array(paired),pitch=np.array(pitch,'f4'))

def screen(d,ids,a):
    # Fit only on current synthetic training groups. Screen both state
    # discrimination and correlation with physically supervised target channels.
    k=d['F'].shape[1];rng=np.random.default_rng(701);ix=rng.choice(len(ids)*k,min(a.screen_rows,len(ids)*k),replace=False);si=ids[ix//k];wi=ix%k
    x=d['F'][si,wi];c=d['C'][si,wi];target=d['T'][si,wi]/SCALE
    model=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=4,max_features='sqrt',class_weight='balanced',n_jobs=a.jobs,random_state=701).fit(x,c)
    cls=np.argsort(model.feature_importances_)[-a.features:]
    # Choose highest absolute feature/target correlations; remove constants.
    X=x.astype('f4');X-=X.mean(0);X/=np.maximum(X.std(0),1e-5);Z=target-target.mean(0);Z/=np.maximum(Z.std(0),1e-5)
    co=np.max(abs(X.T@Z/len(X)),axis=1);geo=np.argsort(co)[-max(1,a.features//2):]
    return np.unique(np.r_[cls,geo])

def context(d,ids,sel):
    # Orthogonal indexing selects columns without copying the entire raw cache.
    f=d['F'][np.ix_(np.asarray(ids),np.arange(d['F'].shape[1]),sel)].astype('f4',copy=False)
    n,k,m=f.shape;cs=np.concatenate([np.zeros((n,1,m),'f4'),np.cumsum(f,axis=1,dtype='f4')],axis=1);e=np.arange(1,k+1);short=(cs[:,e]-cs[:,np.maximum(0,e-4)])/np.minimum(e,4)[None,:,None];long=(cs[:,e]-cs[:,np.maximum(0,e-16)])/np.minimum(e,16)[None,:,None];early=cs[:,np.minimum(e,4)]/np.minimum(e,4)[None,:,None]
    # All values at window j depend only on windows <=j. Include pitch in nm,
    # not scan ID, label, sample category or true degradation onset.
    return np.concatenate([f,(short-long).astype('f4'),(f-early).astype('f4'),np.broadcast_to(d['pitch'][ids,None,None],(n,k,1))],axis=2)

def boosted(a,head=False):
    if a.backend=='catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=a.head_iterations if head else a.iterations,depth=5 if head else 6,learning_rate=.065,l2_leaf_reg=6,random_seed=701,thread_count=a.jobs,verbose=False,allow_writing_files=False)
    return HistGradientBoostingClassifier(max_iter=a.head_iterations if head else a.iterations,learning_rate=.065,max_leaf_nodes=15 if head else 23,min_samples_leaf=12 if head else 25,l2_regularization=4,early_stopping=False,random_state=701)

def fit_local(d,ids,a):
    sel=screen(d,ids,a);x=context(d,ids,sel);n,k,m=x.shape;x=x.reshape(-1,m);c=d['C'][ids].ravel().astype(int);w=old.balanced(c,np.repeat(np.arange(n),k));
    # Weight early/late active states equally per scan; actual transition windows
    # are not discarded. Geometry fits use the same state-balanced weights.
    with threadpool_limits(limits=a.jobs):
        clf=boosted(a).fit(x,c,sample_weight=w)
        geo=ExtraTreesRegressor(n_estimators=a.geo_trees,min_samples_leaf=8,max_depth=17,max_features=.5,n_jobs=a.jobs,random_state=702).fit(x,d['T'][ids].reshape(-1,9)/SCALE,sample_weight=w)
        # Matched ideal clean-vs-damaged residuals exist only for paired scans.
        # Train this head on those rows, not on fake zero targets from old scans.
        ok=np.repeat(d['paired'][ids],k);res=None
        if ok.sum()>=20:
            res=ExtraTreesRegressor(n_estimators=max(16,a.geo_trees//2),min_samples_leaf=8,max_depth=15,max_features=.5,n_jobs=a.jobs,random_state=703).fit(x[ok],np.log1p(np.maximum(d['R'][ids].reshape(-1,2)[ok],0)),sample_weight=w[ok])
    log('Local fit:',len(ids),'scans,',len(c),'windows,',len(sel),'physics features,',a.backend)
    return dict(sel=sel,clf=clf,geo=geo,res=res)

def infer_local(m,d,ids,a):
    x=context(d,ids,m['sel']);n,k,j=x.shape;x=x.reshape(-1,j)
    with threadpool_limits(limits=a.jobs):
        q=old.prob(m['clf'],x).reshape(n,k,5);g=m['geo'].predict(x).reshape(n,k,9).astype('f4');r=np.zeros((n,k,2),'f4') if m['res'] is None else m['res'].predict(x).reshape(n,k,2).astype('f4')
    return q,g,r

def trajectory(q,g,r,geometry=True):
    """Mechanism-specific suffix evidence, gradual versus abrupt geometry change,
    and covariance between predicted local states and predicted physical geometry.
    Only predictions enter this head (never true geometry, onset, residual)."""
    n,k,_=q.shape;z=old.sequence_features(q)
    # Fixed-duration evidence: max/mean of contiguous candidate runs, not
    # isolated spikes. Correlated neighboring windows are not independent votes.
    extra=[]
    for width in (2,4,8,16):
        w=min(k,width);cs=np.concatenate([np.zeros((n,1,5)),q.cumsum(1)],axis=1);av=(cs[:,w:]-cs[:,:-w])/w;extra.extend([av.max(1),av[:,-1]])
    z=np.column_stack([z,*extra])
    if not geometry:return z.astype('f4')
    a=np.concatenate([g,r],axis=2);early=a[:,:min(k,4)].mean(1);last=a[:,-min(k,8):].mean(1);jump=np.diff(a,axis=1);t=np.linspace(-1,1,k);slope=(a*t[None,:,None]).sum(1)/max(EPS,(t*t).sum());
    # Geometry evolution and cross-correlations. Each mechanism has its own
    # inferred post-event interval; no supplied onset or class needed.
    odds=np.log(np.maximum(q[:,:,1:],EPS))-np.log(np.maximum(q[:,:,:1],EPS));suf=np.cumsum(odds[:,::-1],axis=1)[:,::-1]/np.sqrt(np.arange(k,0,-1)[None,:,None]);cp=suf.argmax(1);parts=[]
    for c in range(4):
        post=np.arange(k)[None,:]>=cp[:,c,None];w=post.astype('f4');w/=w.sum(1,keepdims=True);post_mean=(a*w[:,:,None]).sum(1);cond=q[:,:,c+1];cond=cond/np.maximum(cond.sum(1,keepdims=True),EPS);parts.extend([post_mean-early,(a*cond[:,:,None]).sum(1)])
    centered=a-a.mean(1,keepdims=True);cq=q-q.mean(1,keepdims=True);corr=np.einsum('nki,nkj->nij',cq,centered)/max(1,k);corr/=np.maximum(q.std(1)[:,:,None]*a.std(1)[:,None,:],1e-4)
    return np.column_stack([z,early,last,last-early,a.mean(1),a.std(1),a.min(1),a.max(1),slope,np.max(abs(jump),axis=1) if k>1 else np.zeros_like(early),np.mean(abs(jump),axis=1) if k>1 else np.zeros_like(early),corr.reshape(n,-1),*parts]).astype('f4')

def fit_head(x,y,a):
    # Complement the previous logistic sequence head with nonlinear interactions.
    lin=old.fit_head(x,y)
    with threadpool_limits(limits=a.jobs):
        direct=boosted(a,True).fit(x,y,sample_weight=old.balanced(y))
        binary=boosted(a,True).fit(x,(y>0).astype(int),sample_weight=old.balanced((y>0).astype(int)))
        mech=boosted(a,True).fit(x[y>0],y[y>0],sample_weight=old.balanced(y[y>0]))
    return lin,direct,binary,mech

def head_predict(m,x,a):
    with threadpool_limits(limits=a.jobs):
        q,h=old.head_probs(m[0],x);b=m[2].predict_proba(x)[:,1];me=m[3].predict_proba(x);hier=np.zeros((len(x),5));hier[:,0]=1-b;hier[:,m[3].classes_.astype(int)]=b[:,None]*me;direct=old.prob(m[1],x)
    return (.25*q+.25*h+.25*direct+.25*hier).astype('f4'),hier.astype('f4')

def fit_all(d,a):
    n,k=d['C'].shape;q=np.empty((n,k,5),'f4');g=np.empty((n,k,9),'f4');r=np.empty((n,k,2),'f4');folds=StratifiedGroupKFold(3,shuffle=True,random_state=701)
    for i,(tr,te) in enumerate(folds.split(np.zeros(n),d['Y'],d['G']),1):
        assert not set(d['G'][tr])&set(d['G'][te]);log('Synthetic surface fold',i,'/3');m=fit_local(d,tr,a);q[te],g[te],r[te]=infer_local(m,d,te,a);del m;gc.collect()
    # Head training on group-OOF local/geometry predictions. The head's training
    # accuracy is not a synthetic holdout metric and is intentionally not reported.
    heads={name:fit_head(trajectory(q,g,r,use),d['Y'],a) for name,use in [('temporal_only',False),('geometry_temporal',True)]};del q,g,r;gc.collect()
    final=fit_local(d,np.arange(n),a);return dict(local=final,heads=heads,E=d['E'],backend=a.backend)

def infer(m,d,a):
    q,g,r=infer_local(m['local'],d,np.arange(len(d['Y'])),a);out={}
    for name,use in [('temporal_only',False),('geometry_temporal',True)]:
        out[name],out[name+'_hier']=head_predict(m['heads'][name],trajectory(q,g,r,use),a)
    return out,q,g,r

def align(path,name,ids,y,columns):
    z=old.readzip(path,name).set_index('scan_id');assert z.index.is_unique and set(z.index)==set(ids);z=z.loc[ids];assert np.array_equal(z.true.to_numpy(),y);p=z[columns].to_numpy(float);assert np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(1),1,atol=1e-4);return p

def baseline(a,tag,ids,y):
    roots=[a.local/'AFM_Final_Stretch'/'Final_Stretch_Results.zip',a.local/'AFM_Final_Stretch_2750'/'Final_Stretch_Results.zip'];p=[align(f,tag+'_predictions.csv',ids,y,P) for f in roots];ans={'stretch2000':p[0],'stretch2750':p[1],'stretch_mean':(p[0]+p[1])/2}
    if a.btr_results:
        b=align(a.btr_results,tag+'_predictions.csv',ids,y,['btr_'+k for k in P]);ans['stretch_btr10']=.9*ans['stretch_mean']+.1*b;ans['stretch_btr20']=.8*ans['stretch_mean']+.2*b
    return ans

def candidates(a,tag,d,ids,new):
    base=baseline(a,tag,ids,d['Y']);out=dict(base,**new);p=base['stretch_mean'];h=new['geometry_temporal'];n=new['temporal_only']
    # Fixed compact set of arms; avoids a huge validation-driven grid search.
    for k,w in [('25',.25),('50',.5),('75',.75)]:out['geometry_blend'+k]=(1-w)*p+w*h;out['temporal_blend'+k]=(1-w)*p+w*n
    if 'stretch_btr10' in base:
        out['geometry_btr25']=.75*base['stretch_btr10']+.25*h;out['geometry_btr50']=.5*base['stretch_btr10']+.5*h
    return out

def evaluate(a,tag,d,ids,new,q,g,r,arms,winner,cross=None):
    y=d['Y'];rows=[];pr=pd.DataFrame(dict(scan_id=ids,true=y));probs=[]
    if cross is not None:arms=dict(arms,crossfit_selection=cross)
    for name,p in arms.items():
        pred=p.argmax(1);cm=confusion_matrix(y,pred,labels=range(5));rows.append(dict(split=tag,model=name,selected=name==winner,accuracy=float((pred==y).mean()),binary=float(((pred>0)==(y>0)).mean()),macro_f1=f1_score(y,pred,average='macro',zero_division=0),**{f'recall{i}':cm[i,i]/max(1,cm[i].sum()) for i in range(5)}));pr[name]=pred
        if name==winner:
            for j in range(5):pr[P[j]]=p[:,j]
            pd.DataFrame(cm).to_csv(a.out/f'{tag}_selected_confusion.csv',index=False)
        pp=pd.DataFrame(p,columns=P);pp.insert(0,'scan_id',ids);pp.insert(1,'model',name);probs.append(pp)
    pr.to_csv(a.out/f'{tag}_predictions.csv',index=False);pd.concat(probs,ignore_index=True).to_csv(a.out/f'{tag}_all_class_probabilities.csv.gz',index=False)
    # Prefix-causal 16-line updates; no use of future windows for interpolation.
    E=d['E'];N=int(E[-1])+1;ix=np.searchsorted(E,np.arange(N),side='right')-1;valid=ix>=0;pp=np.zeros((len(y),N,5),'f4');pp[:,:,0]=1;pp[:,valid]=q[:,ix[valid]];df=pd.DataFrame(pp.reshape(-1,5),columns=P);df.insert(0,'scan_id',np.repeat(np.asarray(ids),N));df.insert(1,'line',np.tile(np.arange(N),len(y)));df['prob']=1-df.p0;df['true']=(d['CF'].ravel()>0).astype(int);df.to_csv(a.out/f'{tag}_line_probabilities.csv.gz',index=False)
    line_stats=dict(split=tag,n_lines=len(df),roc_auc=float(roc_auc_score(df.true,df.prob)) if df.true.nunique()==2 else None,line_accuracy=float((df.true==(df.prob>=.5)).mean()),note='No alarm threshold fitted in this experiment');(a.out/f'{tag}_line_metrics.json').write_text(json.dumps(line_stats,indent=2))
    # These geometry predictions are unconditional state mixtures, not unique BTR
    # tip shapes. Compare against physical targets only in evaluation.
    geo=g*SCALE;gd=pd.DataFrame(dict(scan_id=np.repeat(np.asarray(ids),len(E)),line=np.tile(E,len(y)),true_class=d['C'].ravel()))
    for j in range(9):gd[f'pred_{j}']=geo[:,:,j].ravel();gd[f'true_{j}']=d['T'][:,:,j].ravel()
    gd.to_csv(a.out/f'{tag}_geometry.csv.gz',index=False)
    gr=[]
    for j,name,cl in [(0,'primary_radius_nm',[1,2]),(1,'plateau_radius_nm',[2]),(3,'secondary_separation_nm',[3]),(6,'secondary_height_offset_nm',[3]),(7,'secondary_radius_nm',[3])]:
        v=gd[gd.true_class.isin(cl)];gr.append(dict(parameter=name,n=len(v),mae=float(abs(v[f'true_{j}']-v[f'pred_{j}']).mean())))
    v=gd[gd.true_class==3];angle=np.angle(np.exp(1j*(np.arctan2(v.true_5,v.true_4)-np.arctan2(v.pred_5,v.pred_4))));gr.append(dict(parameter='axial_orientation_deg',n=len(v),mae=float(np.mean(abs(angle))*90/np.pi)))
    pd.DataFrame(gr).to_csv(a.out/f'{tag}_geometry_metrics.csv',index=False)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local',type=Path,default=L);p.add_argument('--synthetic',type=Path,default=old.ROOT);p.add_argument('--extra-cache',type=Path);p.add_argument('--out',type=Path,default=L/'AFM_Geometry_Temporal');p.add_argument('--jobs',type=int,default=4);p.add_argument('--backend',choices=['auto','catboost','hist'],default='auto');p.add_argument('--features',type=int,default=112);p.add_argument('--screen-rows',type=int,default=35000);p.add_argument('--iterations',type=int,default=220);p.add_argument('--head-iterations',type=int,default=160);p.add_argument('--geo-trees',type=int,default=64);p.add_argument('--new-groups',type=int,default=0);p.add_argument('--btr-results',type=Path);p.add_argument('--allow-base-only',action='store_true');p.add_argument('--check-only',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);t=time.monotonic()
    if a.backend=='auto':a.backend='catboost' if importlib.util.find_spec('catboost') is not None else 'hist'
    if a.backend=='catboost' and importlib.util.find_spec('catboost') is None:raise ImportError('CatBoost missing; use --backend hist or install catboost in a compatible environment.')
    tr,de,va,ref,cv,cf,val,vm,vf=get_paths(a);log('Preflight:',len(tr),'synthetic scans;',len(de),'development;',len(va),'validation; backend',a.backend)
    baseline(a,'development',ref.scan_id,ref.true.to_numpy());baseline(a,'official_val',val.scan_id,val.true.to_numpy())
    if a.check_only:return
    d=load(tr);m=fit_all(d,a);joblib.dump(m,a.out/'geometry_temporal_models.joblib',compress=3);del d;gc.collect()
    d=load(de);new,q,g,r=infer(m,d,a);A=candidates(a,'development',d,ref.scan_id,new);y=d['Y'];fold=ref.fold.to_numpy();cross=np.zeros((len(y),5));choices=[]
    for k in np.unique(fold):
        te=fold==k;win=old.select({n:p[~te] for n,p in A.items()},y[~te]);cross[te]=A[win][te];choices.append(str(win))
    winner=old.select(A,y);log('Frozen development choice:',winner,'; cross-fit accuracy:',float((cross.argmax(1)==y).mean()))
    rows=evaluate(a,'development',d,ref.scan_id,new,q,g,r,A,winner,cross);config=dict(selected=winner,crossfit_choices=choices,synthetic_scans=len(tr),backend=a.backend,validation='previously inspected labelled simulated validation; not blind',notes='Full-image mechanism classification; local state probabilities at completed windows. Geometry and matched residuals are synthetic supervision only. Prior stretch branches were already selected using development labels; secondary crossfit is not a fully nested end-to-end estimate. No official streaming submission adapter.');(a.out/'selection.json').write_text(json.dumps(config,indent=2));m['selection']=config;joblib.dump(m,a.out/'geometry_temporal_models.joblib',compress=3);del d,new,q,g,r,A;gc.collect()
    d=load(va);new,q,g,r=infer(m,d,a);A=candidates(a,'official_val',d,val.scan_id,new);rows+=evaluate(a,'official_val',d,val.scan_id,new,q,g,r,A,winner);df=pd.DataFrame(rows);df.to_csv(a.out/'metrics.csv',index=False);log(df.to_string(index=False));log('Elapsed seconds:',round(time.monotonic()-t));
    with zipfile.ZipFile(a.out/'Geometry_Temporal_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.is_file() and f.suffix in ('.csv','.gz','.json'):z.write(f,f.name)
    log('Complete:',a.out/'Geometry_Temporal_Results.zip')

if __name__=='__main__':main()
