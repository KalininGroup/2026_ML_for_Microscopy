#!/usr/bin/env python3
"""Counterfactual AFM temporal learning: matched healthy/damaged supervision,
mechanism-conditional geometry, morphology diversity, grouped cross-fitting.
Requires afm_geometry_temporal_ensemble.py and its existing dependencies/caches.
Synthetic biological morphologies are approximations, NOT measured AFM data.
No clean counterpart, true onset, true class, surface category or scan ID is
used as an inference feature. Full-image class head; causal local-state scores.
"""
import argparse, gc, json, re, time, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import joblib
import afm_geometry_temporal_ensemble as geo
old=geo.old; L=geo.L; P=geo.P; EPS=1e-6
# Fixed interpretable line descriptors in the original line.extract bank.
# 16-line trailing mean: relief, RMS, slope, curvature, trace/retrace difference,
# peak/valley density, flat fraction, replica strength, five spectral fractions.
CF_IDX=np.array([60+i for i in (0,1,2,3,8,17,18,19,23,25,26,27,28,29)])
NAMES=['relief','rms_height','slope90','curvature90','trace_retrace_noise','peak_density','valley_density','flat_fraction','replica_strength','spectral_0','spectral_1','spectral_2','spectral_3','spectral_4']
BIO=['supercoiled_DNA_like','branched_network','protein_clusters','membrane_domains','mixed_morphology','intrinsic_pairs']

def bio_surface(kind,n,p,seed):
    import afm_physics_noise as phy
    rng=np.random.default_rng(seed); z=np.zeros((n,n),'f4'); f=n*p
    def field(sigma):
        q=nd.gaussian_filter(rng.standard_normal((n,n)).astype('f4'),max(.5,sigma/p));return (q-q.mean())/max(float(q.std()),EPS)
    if kind=='intrinsic_pairs':return phy.hard_surface('intrinsic_pairs',n,p,seed)
    if kind in ('supercoiled_DNA_like','branched_network','mixed_morphology'):
        # Independently rotated irregular filament paths, crossing/looped
        # contours, varying diameter and amplitude. Rasterize the centreline,
        # then distance transform a circular cross section in physical nm.
        count=int(np.clip(12*(f/1024)**2,4,180))
        for family in range(3):
            mask=np.zeros((n,n),bool);rad=rng.uniform(1.4,5.5);height=rng.uniform(.7,3.5)
            for _ in range(count//3+1):
                cx,cy=rng.uniform(0,n,2);size=rng.uniform(35,170)/p;t=np.linspace(0,2*np.pi,max(160,int(18*size)))
                if kind=='branched_network':
                    t=np.linspace(0,1,max(160,int(18*size)));x=size*(2*t-1);y=size*(.3*np.sin(3*np.pi*t)+.13*np.sin(11*np.pi*t))
                else:
                    x=size*(np.cos(t)+.25*np.cos(3*t+rng.uniform(0,6)));y=size*(.54*np.sin(2*t)+.20*np.sin(5*t+rng.uniform(0,6)))
                a=rng.uniform(0,2*np.pi);xx=np.rint(cx+x*np.cos(a)-y*np.sin(a)).astype(int);yy=np.rint(cy+x*np.sin(a)+y*np.cos(a)).astype(int);ok=(xx>=0)&(xx<n)&(yy>=0)&(yy<n);mask[yy[ok],xx[ok]]=True
                if kind=='branched_network' and ok.any():
                    j=len(x)//2;u=np.linspace(0,1,len(x)//2);vx=xx[j]+size*u*np.cos(a+1.2);vy=yy[j]+size*u*np.sin(a+1.2);vx=np.rint(vx).astype(int);vy=np.rint(vy).astype(int);ok=(vx>=0)&(vx<n)&(vy>=0)&(vy<n);mask[vy[ok],vx[ok]]=True
            if mask.any():
                d=nd.distance_transform_edt(~mask)*p;np.maximum(z,height*np.sqrt(np.clip(1-(d/max(rad,p*.65))**2,0,1)),out=z)
    if kind in ('protein_clusters','mixed_morphology'):
        q=phy.hard_surface('beads',n,p,seed+18);q=q/max(float(np.ptp(q)),EPS)*rng.uniform(3,12);np.maximum(z,q,out=z)
    if kind in ('membrane_domains','mixed_morphology'):
        q=field(rng.uniform(12,65));h=rng.uniform(2,7);z+=h/(1+np.exp(np.clip(-6*q,-40,40)));z+=.4*field(4)
    z+=rng.uniform(.02,.25)*field(rng.uniform(3,18));z-=z.min();return z.astype('f4')

def sim_group(task):
    import afm_physics_noise as phy
    group,p,folder,modes,n=task;seed=8173000+group;rng=np.random.default_rng(seed);kind=BIO[group%len(BIO)];paths=[folder/f'g{group:04d}_c{k}_n{m}.npz' for k in range(5) for m in modes];design=folder/f'g{group:04d}.json'
    if all(f.is_file() for f in paths) and design.is_file():return paths
    with threadpool_limits(limits=1):
        z=bio_surface(kind,n,p,seed);clean=phy.twin.dilate_rows(z,[phy.tips.TipState()]*n,p);e=np.arange(15,n,16);meta=[]
        for k,kind0 in enumerate(phy.KINDS):
            schedule,info=phy.tips.sample_tip_schedule(kind0,seed=int(rng.integers(2**31)),pixel_size_nm=p,n_lines=n);meta.append(info);on=int(info['onset_line']);ideal=clean if k==0 else phy.twin.dilate_rows(z,schedule,p)+np.array([s.z_offset_nm for s in schedule])[:,None];c=np.where((np.arange(n)>=on)&(k>0),k,0);T=phy.targets(schedule);d=ideal-clean;R=np.array([[np.mean(abs(d[max(0,i-63):i+1])),np.sqrt(np.mean(d[max(0,i-63):i+1]**2))] for i in e]);
            for m in modes:
                path=folder/f'g{group:04d}_c{k}_n{m}.npz'
                if not path.is_file():t,r=phy.add_artifacts(ideal,p,seed+991,m);phy.save(path,t,r,p,k,c,T,R)
    design.write_text(json.dumps(dict(group=group,surface=kind,pitch=p,seed=seed,events=meta),indent=2));return paths

def attach_pairs(d,items):
    # A matched reference must have same underlying group AND noise condition.
    keys=[];refs={}
    for i,(f,g,y) in enumerate(items):
        m=re.fullmatch(r'g\d+_c[0-4]_n([0-2])',f.stem);key=(g,m[1]) if m and d['paired'][i] else None;keys.append(key)
        if key is not None and y==0:
            if key in refs:raise ValueError('Duplicate matched clean reference')
            refs[key]=i
    d['pair']=np.array([refs.get(k,-1) if k is not None else -1 for k in keys]);return d

def reg(a,seed=801):return ExtraTreesRegressor(n_estimators=a.geo_trees,min_samples_leaf=6,max_depth=17,max_features=.6,n_jobs=a.jobs,random_state=seed)

def fit_local(d,ids,a):
    sel=geo.screen(d,ids,a);x=geo.context(d,ids,sel);n,k,m=x.shape;xx=x.reshape(-1,m);c=d['C'][ids].ravel().astype(int);T=d['T'][ids].reshape(-1,9)/geo.SCALE;w=old.balanced(c,np.repeat(np.arange(n),k));models={}
    with threadpool_limits(limits=a.jobs):
        clf=geo.boosted(a).fit(xx,c,sample_weight=w)
        # Independent conditional geometry heads avoid zero-target shrinkage.
        # At inference none of these heads receives the true class.
        for name,classes,cols in [('radius',[1,2],[0]),('plateau',[2],[1]),('double',[3],[3,4,5,6,7])]:
            ok=np.isin(c,classes)
            if ok.sum()<8:raise ValueError('Too few local states for '+name)
            models[name]=(cols,reg(a,802+len(models)).fit(xx[ok],(T[ok][:,cols].ravel() if len(cols)==1 else T[ok][:,cols]),sample_weight=w[ok]))
        # Learn signed changes of measurable descriptors relative to the exact
        # same surface and noise realization; not just an unsigned RMS target.
        pair=d['pair'][ids];ok=(pair>=0)&np.isin(pair,ids)
        if ok.sum()<5:raise ValueError('Too few matched training scans')
        base=d['F'][np.ix_(ids[ok],np.arange(k),CF_IDX)];ref=d['F'][np.ix_(pair[ok],np.arange(k),CF_IDX)];scale=np.maximum(np.std(ref,axis=(0,1)),1e-3);delta=np.clip((base-ref)/scale,-10,10)
        target=np.concatenate([delta,np.log1p(np.maximum(d['R'][ids[ok]],0))],axis=2)
        cf=reg(a,809).fit(x[ok].reshape(-1,m),target.reshape(-1,target.shape[-1]),sample_weight=w.reshape(n,k)[ok].ravel())
    print('Fit',len(ids),'scans; matched',int(ok.sum()),'; conditional radius/plateau/double + counterfactual',flush=True)
    return dict(sel=sel,clf=clf,models=models,cf=cf,scale=scale)

def infer_local(model,d,ids,a):
    x=geo.context(d,ids,model['sel']);n,k,m=x.shape;xx=x.reshape(-1,m)
    with threadpool_limits(limits=a.jobs):
        q=old.prob(model['clf'],xx).reshape(n,k,5);g=np.zeros((n,k,9),'f4');g[:,:,2]=q[:,:,3];g[:,:,8]=q[:,:,4]
        for name,(cols,regressor) in model['models'].items():g[:,:,cols]=regressor.predict(xx).reshape(n,k,len(cols))
        r=model['cf'].predict(xx).reshape(n,k,-1).astype('f4')
    return q,g,r

def fit_all(d,a):
    n,k=d['C'].shape;q=np.empty((n,k,5),'f4');g=np.empty((n,k,9),'f4');r=np.empty((n,k,len(CF_IDX)+2),'f4')
    for i,(tr,te) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=809).split(np.zeros(n),d['Y'],d['G']),1):
        assert not set(d['G'][tr])&set(d['G'][te]);print('Counterfactual fold',i,'/3',flush=True);m=fit_local(d,tr,a);q[te],g[te],r[te]=infer_local(m,d,te,a);del m;gc.collect()
    # Two distinct heads so effect of counterfactual supervision is measurable.
    heads={name:geo.fit_head(geo.trajectory(q,g,rr,True),d['Y'],a) for name,rr in [('conditional_geometry',r[:,:,-2:]),('counterfactual',r)]};del q,g,r;gc.collect();return dict(local=fit_local(d,np.arange(n),a),heads=heads,E=d['E'],backend=a.backend)

def infer(model,d,a):
    q,g,r=infer_local(model['local'],d,np.arange(len(d['Y'])),a);new={}
    for name,rr in [('conditional_geometry',r[:,:,-2:]),('counterfactual',r)]:new[name],new[name+'_hier']=geo.head_predict(model['heads'][name],geo.trajectory(q,g,rr,True),a)
    return new,q,g,r

def candidates(a,tag,d,ids,new):
    base=geo.baseline(a,tag,ids,d['Y']);strong=.3*base['stretch2000']+.6*base['stretch2750']
    if a.btr_results:strong+=.1*geo.align(a.btr_results,tag+'_predictions.csv',ids,d['Y'],['btr_'+k for k in P])
    else:strong/=.9
    g=geo.align(a.geometry_results,tag+'_predictions.csv',ids,d['Y'],P);out=dict(base,**new,prior_strong=strong,prior_geometry=g);h=new['counterfactual'];j=new['conditional_geometry']
    for name,w in [('10',.1),('25',.25),('50',.5)]:out['counterfactual_blend'+name]=(1-w)*strong+w*h;out['conditional_blend'+name]=(1-w)*strong+w*j
    out['threeway']=.65*strong+.2*h+.15*g;return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local',type=Path,default=L);p.add_argument('--synthetic',type=Path,default=old.ROOT);p.add_argument('--out',type=Path,default=L/'AFM_Counterfactual_Twin');p.add_argument('--extra-cache',type=Path);p.add_argument('--varied-cache',type=Path);p.add_argument('--geometry-results',type=Path);p.add_argument('--btr-results',type=Path);p.add_argument('--jobs',type=int,default=4);p.add_argument('--bio-groups',type=int,default=24);p.add_argument('--backend',choices=['auto','hist','catboost'],default='auto');p.add_argument('--features',type=int,default=80);p.add_argument('--screen-rows',type=int,default=30000);p.add_argument('--iterations',type=int,default=160);p.add_argument('--head-iterations',type=int,default=120);p.add_argument('--geo-trees',type=int,default=40);p.add_argument('--check-only',action='store_true');a=p.parse_args();a.new_groups=0;a.allow_base_only=False;a.out.mkdir(parents=True,exist_ok=True)
    import importlib.util
    if a.backend=='auto':a.backend='catboost' if importlib.util.find_spec('catboost') else 'hist'
    a.geometry_results=a.geometry_results or a.local/'AFM_Geometry_Temporal'/'Geometry_Temporal_Results.zip';a.varied_cache=a.varied_cache or a.local/'AFM_Geometry_Temporal'/'varied_cache'
    if a.btr_results is None:
        candidate=a.local/'AFM_Blind_Tip'/'Blind_Tip_Results.zip'
        if candidate.is_file():a.btr_results=candidate
    tr,de,va,ref,cv,cf,val,vm,vf=geo.get_paths(a);groups={}
    for f in sorted(a.varied_cache.glob('g*_c*_n*.npz')):
        m=re.fullmatch(r'g(\d+)_c([0-4])_n([0-2])',f.stem)
        if m:groups.setdefault(m[1],[]).append((f,'varied:prior'+m[1],int(m[2])))
    if not groups or any(len(v)!=15 for v in groups.values()):raise ValueError('Missing/incomplete previous varied_cache; pass --varied-cache')
    tr += [v for values in groups.values() for v in values];print('Existing training:',len(tr),'scans; new morphology:',a.bio_groups*10,'scans',flush=True)
    for tag,dd in [('development',ref),('official_val',val)]:geo.align(a.geometry_results,tag+'_predictions.csv',dd.scan_id,dd.true.to_numpy(),P);geo.baseline(a,tag,dd.scan_id,dd.true.to_numpy())
    if a.check_only:return
    folder=a.out/'bio_cache';folder.mkdir(exist_ok=True);rng=np.random.default_rng(8173);tasks=[(i,float(rng.choice([1,2,3,5])),folder,[1,2],1024) for i in range(a.bio_groups)]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,files in enumerate(pool.map(sim_group,tasks),1):
            tr += [(f,'varied:bio'+f.stem.split('_')[0],int(f.stem.split('_')[1][1:])) for f in files];print('Biological morphology group',i,'/',len(tasks),flush=True)
    d=attach_pairs(geo.load(tr),tr);m=fit_all(d,a);joblib.dump(m,a.out/'counterfactual_models.joblib',compress=3);del d;gc.collect();rows=[]
    for tag,items,dd in [('development',de,ref),('official_val',va,val)]:
        d=geo.load(items);new,q,g,r=infer(m,d,a);A=candidates(a,tag,d,dd.scan_id,new);y=d['Y'];cross=None
        if tag=='development':
            fold=dd.fold.to_numpy();cross=np.empty((len(y),5));choices=[]
            for f in np.unique(fold):
                te=fold==f;w=old.select({k:v[~te] for k,v in A.items()},y[~te]);cross[te]=A[w][te];choices.append(w)
            win=old.select(A,y);print('Selected',win,'crossfit',np.mean(cross.argmax(1)==y),flush=True);m['selection']=dict(selected=win,fold_choices=choices);joblib.dump(m,a.out/'counterfactual_models.joblib',compress=3)
        rows+=geo.evaluate(a,tag,d,dd.scan_id,new,q,g,r,A,win,cross);R=pd.DataFrame(r.reshape(-1,r.shape[-1]),columns=NAMES+['log_mean_ideal_difference','log_rms_ideal_difference']);R.insert(0,'scan_id',np.repeat(dd.scan_id.to_numpy(),len(d['E'])));R.insert(1,'line',np.tile(d['E'],len(y)));R.to_csv(a.out/f'{tag}_counterfactual_evidence.csv.gz',index=False);del d,new,q,g,r,A;gc.collect()
    pd.DataFrame(rows).to_csv(a.out/'metrics.csv',index=False);(a.out/'selection.json').write_text(json.dumps(dict(**m['selection'],training_scans=len(tr),backend=a.backend,notes='Synthetic biological shapes, not experimental surfaces. Conditional predictions not unique BTR; full-image classification, causal local scores. Prior branches already selected on development. No blind score.'),indent=2));
    with zipfile.ZipFile(a.out/'Counterfactual_Twin_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.is_file() and f.suffix in ('.csv','.gz','.json'):z.write(f,f.name)
    print('Complete:',a.out/'Counterfactual_Twin_Results.zip',flush=True)
if __name__=='__main__':main()
