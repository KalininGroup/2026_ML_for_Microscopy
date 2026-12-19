#!/usr/bin/env python3
"""Offline geometry-supervised AFM benchmark. No true geometry is used as inference input.
Challenge-rich: cached 116-feature trajectories + full objects. Common domain:
existing line caches, challenge-only / synthetic-only / pooled. Outputs CV first.
"""
import argparse, hashlib, json, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, f1_score
from scipy.ndimage import median_filter
import joblib
H=Path.home(); LOCAL=H/'AFM_Local'; N=1024; K=5
CL=['healthy','blunting','fracture','double_tip','debris']
G=['radius_nm','plateau_radius_nm','second_present','second_separation_nm','axis_cos2','axis_sin2','second_dz_nm','second_radius_nm','debris_present']
SCALE=np.array([40,30,1,40,1,1,3,6,1],dtype='f4')
CSV=['true_primary_radius_nm','true_plateau_radius_nm','true_second_apex_present','true_second_separation_nm','true_second_dx_nm','true_second_dy_nm','true_second_dz_nm','true_second_radius_nm','true_debris_present']

def finite(x):
    """Neutral numeric fill; explicit validity indicators accompany missing inputs."""
    return np.nan_to_num(np.asarray(x,dtype='f4'),nan=0.,posinf=0.,neginf=0.)

def clean(x):
    x=np.asarray(x,dtype='f4').copy();x[~np.isfinite(x)]=np.nan;return x

def encode(x):
    x=clean(x);return np.concatenate([finite(x),np.isfinite(x).astype('f4')],axis=-1)

def from_columns(z):
    a=np.asarray(z,float).copy(); present=a[:,2]>0; dx=a[:,4].copy();dy=a[:,5].copy();r2=dx*dx+dy*dy
    a[:,4]=np.divide(dx*dx-dy*dy,r2,out=np.zeros(len(a)),where=present&(r2>0));a[:,5]=np.divide(2*dx*dy,r2,out=np.zeros(len(a)),where=present&(r2>0))
    a[~present,3:8]=0
    if not np.isfinite(a).all():raise ValueError('Missing geometry for an active apex')
    return a.astype('f4')

def load_truth(path):
    d=pd.read_csv(path,dtype={'scan_id':str});d=d[d.split=='train'];out={}
    for sid,v in d.groupby('scan_id'):
        v=v.sort_values('scan_line');assert np.array_equal(v.scan_line,np.arange(N)),sid
        out[sid]=(v.true_active_class.to_numpy(int),from_columns(v[CSV]))
    if len(out)!=150:raise ValueError(f'Expected 150 training scans, got {len(out)}')
    return out

def find_truth(a):
    if a.geometry:return a.geometry
    choices=[Path.cwd()/'AFM_Original_Geometry_Targets.csv',H/'Downloads/AFM_Original_Geometry_Targets.csv',LOCAL/'AFM_Original_Geometry_Targets.csv',H/'Library/CloudStorage/OneDrive-TheUniversityofManchester/Hackathon2026/AFM_Original_Geometry_Targets.csv']
    for p in choices:
        if p.is_file():return p
    raise SystemExit('Geometry CSV missing. Download supplied CSV or pass --geometry /path/to/AFM_Original_Geometry_Targets.csv')

def summary(x):
    # Never impute a physical measurement with an unphysical sentinel.
    x=clean(x)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        early=np.nanmedian(x[:max(1,len(x)//10)],axis=0)
        tail=np.nanmedian(x[-max(2,len(x)//5):],axis=0)
        delta=x-early;j=np.diff(x,axis=0)
        a=[early,tail,tail-early,np.nanmedian(x,axis=0),*np.nanpercentile(delta,[10,90],axis=0),np.nanpercentile(abs(j),90,axis=0),np.nanmax(abs(j),axis=0)]
    # Include coverage and validity of each derived statistic, not just imputed values.
    return np.r_[encode(np.concatenate(a)),np.isfinite(x).mean(axis=0)].astype('f4')

def line_data(x):
    x=clean(x)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        early=np.nanmedian(x[:max(1,len(x)//10)],axis=0)
        # NaN-aware median: do not propagate missing samples to neighbouring rows.
        pad=np.pad(x,((1,1),(0,0)),mode='edge')
        sm=np.nanmedian(np.stack([pad[:-2],pad[1:-1],pad[2:]]),axis=0)
    return encode(np.column_stack([x,x-early,sm,sm-early]))

def object_data(path):
    with np.load(path,allow_pickle=False) as z:
        m=z['meta'];f=z['features'];p=z['patches'];edges=z['pairs'];lines=z['lines'];b=z['X'];pitch=float(z['pitch'])
    # Preserve per-object measurements and individual displacement votes.
    counts=np.zeros(len(m));sim=np.zeros(len(m));vec=np.zeros((len(m),2));best=np.zeros(len(m))
    for row in edges:
        u,v=map(int,row[:2]);s=row[4]
        for i in (u,v):
            counts[i]+=1
            if s>best[i]:best[i]=s;vec[i]=row[2:4];sim[i]=s
    if len(m):
        # Include local displacement evidence AND the individual oriented height patch.
        ref=np.full_like(f,np.nan)
        for sign in (-1,1):
            bank=np.flatnonzero((m[:,6]==sign)&(m[:,3]<102)); idx=np.flatnonzero(m[:,6]==sign)
            if len(bank):
                height=np.log(np.maximum(f[:,0],.001));order=bank[np.argsort(height[bank])];pos=np.clip(np.searchsorted(height[order],height[idx]),0,len(order)-1);left=np.maximum(pos-1,0);pos=np.where(abs(height[order[left]]-height[idx])<abs(height[order[pos]]-height[idx]),left,pos);ref[idx]=f[order[pos]]
        D=np.column_stack([encode(np.column_stack([f,(f-ref)/(abs(f)+abs(ref)+.01)])),finite(p.reshape(len(m),-1)),m[:,6],np.full(len(m),pitch),counts,sim,vec]).astype('f4')
    else:D=np.empty((0,4*f.shape[1]+256+6),'f4')
    # Candidate-boundary descriptors from existing full-image 2D ACF and geometry cache.
    return m,D,summary(b)

def object_cache(root,ids):
    dirs=[p for p in root.glob('cache_*') if p.is_dir() and all((p/(s+'.npz')).is_file() for s in ids)]
    if not dirs:return None
    return sorted(dirs,key=lambda p:p.stat().st_mtime,reverse=True)[0]

def line_cache(root,ids):
    dirs=[p for p in root.glob('cache_*') if p.is_dir() and all((p/(s+'.npz')).is_file() for s in ids)]
    if not dirs:raise SystemExit(f'Complete line cache not found under {root}')
    return sorted(dirs,key=lambda p:p.stat().st_mtime,reverse=True)[0]

def scan_features(x,extra=None):
    s=summary(x)
    return np.r_[s,extra] if extra is not None else s

def geom_summary(g):
    # Estimated physical trajectories, not true geometry at inference.
    g=np.asarray(g);return np.r_[summary(g),np.mean(g,axis=0),np.max(g,axis=0)]

def final_targets(g):
    # End-state plus trajectory signature. Blunting and abrupt fracture differ in time.
    return np.r_[g[-1]/SCALE,np.mean(g/SCALE,axis=0),np.max(abs(np.diff(g/SCALE,axis=0)),axis=0)]

def weights(domain,y):
    # Equal total weight per domain and class, within a domain.
    w=np.zeros(len(y),float)
    for dom in np.unique(domain):
        idx=domain==dom
        for c in np.unique(y[idx]):
            q=idx&(y==c);w[q]=1/q.sum()/len(np.unique(y[idx]))
    return w/w.mean()

def classifier(x,y,w,a,seed=61):
    return ExtraTreesClassifier(n_estimators=a.trees,min_samples_leaf=2,max_features=.45,n_jobs=a.jobs,random_state=seed).fit(x,y,sample_weight=w)
def probability(m,x):
    p=np.zeros((len(x),5));p[:,m.classes_]=m.predict_proba(x);return p

def regressor(x,y,w,a,seed=61):
    return ExtraTreesRegressor(n_estimators=a.trees,min_samples_leaf=3,max_features=.5,max_depth=16,n_jobs=a.jobs,random_state=seed).fit(x,y,sample_weight=w)

def rich_arrays(d,a,truth):
    ids=d.scan_id.tolist();oc=object_cache(a.objects,ids); print('Object cache:',oc,flush=True)
    X=[];S=[];obj=[];targets=[]
    for q in d.itertuples():
        with np.load(a.v7/'cache'/'project'/'train'/(q.scan_id+'.npz'),allow_pickle=False) as z:x=z['x'];lines=z['lines'];names=list(z['names'])
        if x.shape!=(31,116) or not np.array_equal(lines,np.arange(63,N,32)):raise ValueError('Unexpected 116-feature cache')
        if not any('forward_' in n for n in names):raise ValueError('Forward physics columns absent')
        if oc:
            if a.object_regression:
                m,od,b=object_data(oc/(q.scan_id+'.npz'));obj.append((m,od))
            else:
                with np.load(oc/(q.scan_id+'.npz'),allow_pickle=False) as z:b=summary(z['X'])
                obj.append(None)
            S.append(scan_features(x,b))
        else:obj.append(None);S.append(scan_features(x))
        X.append(line_data(x));targets.append(truth[q.scan_id][1][lines])
    X=np.stack(X);S=np.stack(S);assert np.isfinite(X).all() and np.isfinite(S).all();return X,S,np.stack(targets),lines,obj

def fit_object(obj,ids,truth,d,a):
    xs=[];ys=[];ws=[];cs=[]
    for i in ids:
        m,x=obj[i];c,g=truth[d.scan_id.iloc[i]];valid=(c[m[:,2]]==c[m[:,3]]) if len(m) else np.zeros(0,bool)
        if not valid.any():continue
        sel=np.flatnonzero(valid)
        if len(sel)>a.max_objects:
            sel=np.random.default_rng(61+i).choice(sel,a.max_objects,replace=False)
        yy=g[m[sel,0]]/SCALE;xx=x[sel];cl=c[m[sel,0]];# equal scan mass, include geometry at each object's centre
        xs.append(xx);ys.append(yy);ws.append(np.full(len(xx),1/len(xx)));cs.append(cl)
    if not xs:return None
    w=np.concatenate(ws);cl=np.concatenate(cs)
    for c in np.unique(cl):w[cl==c]/=w[cl==c].sum()
    return regressor(np.concatenate(xs),np.concatenate(ys),w/w.mean(),a)

def object_predict(model,obj,idx,lines):
    # Object predictions stay individual; aggregate only for scan classification and trajectory output.
    if model is None:return np.zeros((len(idx),len(lines),len(G))),[]
    out=[];records=[]
    for i in idx:
        m,x=obj[i];v=model.predict(x)*SCALE if len(m) else np.empty((0,len(G)));g=np.zeros((len(lines),len(G)));g[:,0]=2
        for j,l in enumerate(lines):
            if len(m):
                dist=abs(m[:,0]-l);sel=np.argsort(dist)[:min(8,len(m))];ww=1/(8+dist[sel]);g[j]=np.average(v[sel],axis=0,weights=ww)
        out.append(g);records.append((i,m,v))
    return np.asarray(out),records

def fit_predict(X,T,domains,y,train,test,a):
    x=X[train];t=T[train];# equal total scan weight then domain/class balance
    w=weights(domains[train],y[train]);w=np.repeat(w,x.shape[1]);active=(abs(t[:,:,0]-t[:,:1,0])>1e-4)|(t[:,:,1]>0)|(t[:,:,2]>0)|(t[:,:,8]>0);cl=np.where(active,y[train,None],0).ravel();domain=np.repeat(domains[train],x.shape[1])
    for dd in np.unique(domain):
        ii=domain==dd;classes=np.unique(cl[ii])
        for c in classes:
            ix=ii&(cl==c);w[ix]/=w[ix].sum()*len(classes)
    m=regressor(x.reshape(-1,x.shape[-1]),(t/SCALE).reshape(-1,len(G)),w/w.mean(),a)
    g=m.predict(X[test].reshape(-1,X.shape[-1])).reshape(len(test),X.shape[1],len(G))*SCALE
    return g,m

def split(d,idx,n,seed):
    yy=d.label.to_numpy();gg=d.group.to_numpy();return [(idx[u],idx[v]) for u,v in StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(np.zeros(len(idx)),yy[idx],gg[idx])]

def save_arm(out,arm,d,idx,fold,prob,g,lines,truth,rows,geo):
    for j,i in enumerate(idx):
        sid=d.scan_id.iloc[i];c,actual=truth[sid];pred=int(np.argmax(prob[j]));rows.append(dict(arm=arm,scan_id=sid,fold=fold,true=int(d.label.iloc[i]),prediction=pred,**{f'p{k}':float(prob[j,k]) for k in range(5)}))
        for k,l in enumerate(lines):
            geo.append(dict(arm=arm,scan_id=sid,fold=fold,line=int(l),true_active_class=int(c[l]),**{f'true_{n}':float(actual[l,h]) for h,n in enumerate(G)},**{f'pred_{n}':float(g[j,k,h]) for h,n in enumerate(G)}))

def report(out,rows,geo):
    p=pd.DataFrame(rows);g=pd.DataFrame(geo);p.to_csv(out/'predictions.csv',index=False);g.to_csv(out/'geometry_predictions.csv.gz',index=False,compression='gzip');rr=[];errs=[]
    for arm,v in p.groupby('arm'):
        r=dict(arm=arm,scans=len(v),accuracy=(v.true==v.prediction).mean(),macro_f1=f1_score(v.true,v.prediction,labels=range(5),average='macro',zero_division=0));cm=confusion_matrix(v.true,v.prediction,labels=range(5));r.update({f'recall_{CL[k]}':cm[k,k]/max(1,cm[k].sum()) for k in range(5)});rr.append(r);pd.DataFrame(cm,index=CL,columns=CL).to_csv(out/(arm+'_confusion.csv'))
    for arm,v in g.groupby('arm'):
        for name in G:
            mask=v.true_second_present>0 if name.startswith('second_') and name!='second_present' or name.startswith('axis_') else np.ones(len(v),bool)
            if name=='radius_nm':mask=v.true_active_class.isin([1,2])
            if name=='plateau_radius_nm':mask=v.true_active_class==2
            q=v[mask];errs.append(dict(arm=arm,target=name,n=len(q),mae=np.mean(abs(q['pred_'+name]-q['true_'+name])) if len(q) else np.nan,constant_baseline_mae=np.mean(abs(q['true_'+name]-(2 if name=='radius_nm' else 0))) if len(q) else np.nan))
        q=v[v.true_second_present>0];dot=q.pred_axis_cos2*q.true_axis_cos2+q.pred_axis_sin2*q.true_axis_sin2;norm=np.hypot(q.pred_axis_cos2,q.pred_axis_sin2);ang=np.degrees(np.arccos(np.clip(dot/np.maximum(norm,1e-9),-1,1)))/2;errs.append(dict(arm=arm,target='axis_angle_deg_mod180',n=len(q),mae=ang.mean(),constant_baseline_mae=np.nan))
    pd.DataFrame(rr).to_csv(out/'comparison.csv',index=False);pd.DataFrame(errs).to_csv(out/'geometry_metrics.csv',index=False);print(pd.DataFrame(rr).to_string(index=False),flush=True)
    with zipfile.ZipFile(out/'Geometry_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in out.iterdir():
            if p.suffix in ('.csv','.gz','.json'):z.write(p,p.name)

def run_arm(name,d,X,S,T,lines,truth,outer,mode,a,rows,geo,obj=None):
    y=d.label.to_numpy(int);dom=d.dataset.to_numpy();sy=np.flatnonzero(dom=='synthetic');pr=np.flatnonzero(dom=='project')
    for fold,(tr,te) in enumerate(outer,1):
        train=tr if mode=='challenge' else sy if mode=='synthetic' else np.r_[tr,sy]
        assert not set(d.group.iloc[train])&set(d.group.iloc[te]); print(f'{name}: fold {fold}/3; {len(train)} train scans',flush=True)
        w=weights(dom[train],y[train]);direct=classifier(S[train],y[train],w,a);p0=probability(direct,S[te]);print(f'{name} fold {fold}: direct accuracy {(p0.argmax(1)==y[te]).mean():.3f}',flush=True)
        # Joint scan-level class + geometry supervision (a single multitask forest).
        # Unlike stacking, this cannot leak an in-sample geometry prediction into a second learner.
        Y=np.column_stack([np.eye(5)[y[train]],np.stack([final_targets(T[i]) for i in train])]);joint=regressor(S[train],Y,w,a);j=joint.predict(S[te]);p1=j[:,:5];p1/=np.maximum(p1.sum(1,keepdims=True),1e-9)
        g,model=fit_predict(X,T,dom,y,train,te,a)
        # Learn a scan-level classifier on cross-fitted geometry trajectories: never use
        # predictions on examples used to fit their geometry regressor.
        cross=np.zeros((len(train),X.shape[1],len(G)));seen=np.zeros(len(train),int);loc={i:k for k,i in enumerate(train)}
        for u,v in split(d,train,2,90+fold):
            gg,_=fit_predict(X,T,dom,y,u,v,a);k=[loc[i] for i in v];cross[k]=gg;seen[k]+=1
        assert (seen==1).all()
        train_g=np.stack([geom_summary(z) for z in cross]);test_g=np.stack([geom_summary(z) for z in g]);head=classifier(np.column_stack([S[train],train_g]),y[train],w,a);p2=probability(head,np.column_stack([S[te],test_g]));
        for suffix,p in [('direct',p0),('multitask',p1),('geometry_stack',p2)]:save_arm(a.out,name+'_'+suffix,d,te,fold,p,g,lines,truth,rows,geo)
        if obj is not None and all(o is not None for o in obj):
            og,records=object_predict(fit_object(obj,train,truth,d,a),obj,te,lines);oc=np.zeros_like(cross);seen[:]=0
            for u,v in split(d,train,2,90+fold):
                gg,_=object_predict(fit_object(obj,u,truth,d,a),obj,v,lines);k=[loc[i] for i in v];oc[k]=gg;seen[k]+=1
            assert (seen==1).all();ogtr=np.stack([geom_summary(z) for z in oc]);ogte=np.stack([geom_summary(z) for z in og]);hh=classifier(np.column_stack([S[train],train_g,ogtr]),y[train],w,a);pp=probability(hh,np.column_stack([S[te],test_g,ogte]));save_arm(a.out,name+'_object_geometry',d,te,fold,pp,og,lines,truth,rows,geo)
            path=a.out/f'objects_fold{fold}.csv.gz';oo=[]
            for i,m,v in records:
                for k in range(len(m)):
                    c,t=truth[d.scan_id.iloc[i]];l=m[k,0];oo.append(dict(scan_id=d.scan_id.iloc[i],y=int(l),x=int(m[k,1]),ymin=int(m[k,2]),ymax=int(m[k,3]),**{f'true_{n}':t[l,h] for h,n in enumerate(G)},**{f'pred_{n}':v[k,h] for h,n in enumerate(G)}))
            pd.DataFrame(oo).to_csv(path,index=False,compression='gzip')
        print(f'{name} fold {fold}: direct {(p0.argmax(1)==y[te]).mean():.3f}, multitask {(p1.argmax(1)==y[te]).mean():.3f}, stack {(p2.argmax(1)==y[te]).mean():.3f}',flush=True)
        pd.DataFrame(rows).to_csv(a.out/'predictions_progress.csv',index=False)
    report(a.out,rows,geo)

def synthetic_truth(path,row):
    # Use recorded geometry, not random regeneration. Accept full states or exact recorded tip parameters.
    c=int(row['degradation_class']);on=int(row['onset_line']);y=np.where((c>0)&(np.arange(N)>=on),c,0);m={};g=np.zeros((N,9));g[:,0]=np.nan
    with np.load(path,allow_pickle=False) as z:
        if 'metadata' in z:
            try:m=json.loads(str(z['metadata'].item()))
            except (ValueError,TypeError):pass
        if 'tip_radius_per_line' in z:g[:,0]=z['tip_radius_per_line']
        if 'plateau_width_per_line_nm' in z:g[:,1]=z['plateau_width_per_line_nm']/2
    mp=path.parent/'metadata.json'
    if mp.is_file():m={**m,**json.loads(mp.read_text())}
    states=m.get('tip_states');params=m.get('tip_params',row.get('tip_params',row.get('tip_params_json')))
    if params is None and isinstance(m.get('tip'),dict):params=m['tip'].get('tip_params',m['tip'].get('params'))
    if isinstance(params,str):params=json.loads(params)
    if not isinstance(params,dict):params=None
    if states is not None:
        if len(states)!=N:raise ValueError('Invalid tip_states length')
        for l,s in enumerate(states):
            g[l,0]=s['radius_nm'];g[l,1]=s.get('plateau_radius_nm',0);a=s.get('second_apex');g[l,8]=bool(s.get('debris') or s.get('debris_cluster'))
            if a is not None:
                dx,dy,dz,r=a;g[l,2:8]=[1,np.hypot(dx,dy),dx,dy,dz,r]
    else:
        if not np.isfinite(g[:,0]).all():raise ValueError('No recorded radius trajectory')
        if c==2:
            if params is None:raise ValueError('No recorded fracture parameters')
            g[on:,1]=params.get('plateau_radius_nm',0)
        if c==3:
            if params is None or 'offset_nm' not in params:raise ValueError('No recorded double-tip parameters')
            dx,dy,dz=params['offset_nm'];g[on:,2:8]=[1,np.hypot(dx,dy),dx,dy,dz,params['radius_nm']]
        if c==4:g[on:,8]=1
    if c==3 and not np.any(g[:,2]):raise ValueError('Double-tip scan missing apex truth')
    if c==2 and not np.any((g[:,1]>0)|(abs(g[:,0]-g[0,0])>1e-4)):raise ValueError('Fracture scan missing geometry change')
    if c==1 and not np.any(abs(g[:,0]-g[0,0])>1e-4):raise ValueError('Blunting scan missing radius change')
    return y,from_columns(g)

def common_arrays(d,truth,a):
    root=line_cache(a.line,d.scan_id.tolist());grid=np.arange(0,N,32);X=[];S=[];T=[]
    for sid in d.scan_id:
        with np.load(root/(sid+'.npz'),allow_pickle=False) as z:x=z['x'][grid]
        X.append(line_data(x));S.append(summary(x));T.append(truth[sid][1][grid])
    assert all(np.isfinite(v).all() for v in X+S);return X,S,T,grid

def augment(d,truth,X,S,T,grid,a):
    folder=a.synthetic/'train' if (a.synthetic/'train').is_dir() else a.synthetic;manifest=pd.read_csv(folder/'manifest.csv',dtype={'scan_id':str,'seed_surface':str});cache=a.augmented;dirs=list(cache.glob('synthetic_cache_*_step*'));rows=[];fail=[]
    for i,q in enumerate(manifest.to_dict('records'),1):
        sid=q['scan_id'];src=folder/sid/'scan.npz'
        matches=[p/('synthetic_'+sid+'.npz') for p in dirs if (p/('synthetic_'+sid+'.npz')).is_file()]
        try:
            if not src.is_file():raise ValueError('Missing raw scan archive')
            if not matches:raise ValueError('Missing existing line cache')
            path=sorted(matches,key=lambda p:p.stat().st_mtime,reverse=True)[0];step=int(path.parent.name.rsplit('step',1)[1]);assert np.all(grid%step==0)
            with np.load(path,allow_pickle=False) as z:x=z['x'][grid//step]
            if x.shape!=(len(grid),X[0].shape[1]//8):raise ValueError('Feature shape mismatch')
            y,g=synthetic_truth(src,q);truth['syn:'+sid]=(y,g);X.append(line_data(x));S.append(summary(x));T.append(g[grid]);rows.append(dict(scan_id='syn:'+sid,group='syn:'+str(q['seed_surface']),label=int(q['degradation_class']),onset=int(q['onset_line']),dataset='synthetic'))
        except (ValueError,KeyError,TypeError,AssertionError,OSError) as e:fail.append(dict(scan_id=sid,reason=str(e)))
        if i%100==0:print(f'Synthetic geometry {i}/{len(manifest)}, accepted {len(rows)}',flush=True)
    pd.DataFrame(fail,columns=['scan_id','reason']).to_csv(a.out/'synthetic_skipped.csv',index=False);print(f'Synthetic accepted {len(rows)}/{len(manifest)}',flush=True)
    if not rows or set(r['label'] for r in rows)!=set(range(5)):raise SystemExit('Synthetic cache/truth incomplete; challenge-rich results preserved. See synthetic_skipped.csv.')
    if len(rows)!=len(manifest) and not a.allow_partial:raise SystemExit('Some synthetic scans lack verified geometry/cache. See synthetic_skipped.csv. Use --allow-partial only if acceptable.')
    return pd.concat([d,pd.DataFrame(rows)],ignore_index=True),np.stack(X),np.stack(S),np.stack(T)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--geometry',type=Path);p.add_argument('--synthetic',type=Path);p.add_argument('--v7',type=Path,default=LOCAL/'V7_350');p.add_argument('--line',type=Path,default=LOCAL/'AFM_Line_Detector');p.add_argument('--augmented',type=Path,default=LOCAL/'AFM_Line_Augmented_Surviving');p.add_argument('--objects',type=Path,default=LOCAL/'AFM_Offline_Objects');p.add_argument('--out',type=Path,default=LOCAL/'AFM_Geometry_Corrected');p.add_argument('--jobs',type=int,default=4);p.add_argument('--trees',type=int,default=32);p.add_argument('--object-regression',action='store_true',help='Optional heavy per-object regression; default uses cached full-object regional descriptors');p.add_argument('--max-objects',type=int,default=768,help='Maximum individual training objects per scan when object regression enabled');p.add_argument('--skip-rich',action='store_true');p.add_argument('--allow-partial',action='store_true');p.add_argument('--check-only',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    truth=load_truth(find_truth(a));d=pd.read_csv(a.v7/'selected_scans.csv',dtype={'scan_id':str,'group':str});d=d[(d.dataset=='project')&(d.split=='train')].reset_index(drop=True);assert len(d)==150 and d.scan_id.is_unique
    for q in d.itertuples():
        c,g=truth[q.scan_id];assert c.max()==q.label;assert (q.label==0)==(q.onset<0)
    outer=split(d,np.arange(len(d)),3,61);prev=a.augmented/'onset_predictions.csv'
    if prev.exists():
        v=pd.read_csv(prev).set_index('scan_id').loc[d.scan_id];assert all((v.fold.iloc[te]==f).all() for f,(_,te) in enumerate(outer,1)),'Previous folds differ'
    (a.out/'settings.json').write_text(json.dumps(dict(geometry=str(find_truth(a)),trees=a.trees,synthetic=str(a.synthetic),object_regression=a.object_regression,max_objects=a.max_objects,notes='Missing entries neutral-filled with separate validity masks. Offline only. Three identical challenge folds. True geometry is supervision/evaluation only. Geometry-stack uses inner out-of-fold predictions. Direct and multitask comparators. Common line feature representation across domains; rich branch uses cached 116 and object geometry. No official validation fitting, no forward image reconstruction yet. Secondary axis direction modulo 180 degrees.'),indent=2))
    rows=[];geo=[]
    if not a.skip_rich:
        X,S,T,lines,obj=rich_arrays(d,a,truth);print('Rich cache',X.shape,S.shape,'geometry',T.shape,flush=True)
        if not a.check_only:run_arm('rich_challenge',d,X,S,T,lines,truth,outer,'challenge',a,rows,geo,obj)
        del X,S,T,obj
    X,S,T,grid=common_arrays(d,truth,a);print('Common line cache',len(X),X[0].shape,flush=True)
    if not a.check_only:run_arm('common_challenge',d,np.stack(X),np.stack(S),np.stack(T),grid,truth,outer,'challenge',a,rows,geo)
    if a.synthetic:
        d,X,S,T=augment(d,truth,X,S,T,grid,a)
        if not a.check_only:
            for mode in ('synthetic','combined'):run_arm('common_'+mode,d,X,S,T,grid,truth,outer,mode,a,rows,geo)
    print('Checks complete' if a.check_only else str(a.out/'Geometry_Results.zip'),flush=True)
if __name__=='__main__':main()
