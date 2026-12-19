#!/usr/bin/env python3
"""Matched-surface hard negatives; causal physics windows; original simulator.
Exact reference residual is a TRAINING TARGET, never an inference feature.
"""
import argparse, json, hashlib, sys, zipfile
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import ndimage as nd, signal
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import afm_line_detector as line
import afm_geometry_corrected as g
from engine import twin, tips, surfaces
H=Path.home(); L=H/'AFM_Local'; K=5; STEP=16; N=1024; EPS=1e-6
KINDS=['clean','gradual_blunting','abrupt_fracture','double_tip','debris_pickup']
SURF=['beads','grating','linear_fibers','circular_fibers','pores','bacteria','flat_particles','intrinsic_pairs','lattice','faceted','mixed_boundary']

def hard_surface(kind,n,p,seed):
    if kind in surfaces.SURFACE_KINDS:return surfaces.generate_surface(kind,seed=seed,shape=(n,n),pixel_size_nm=p)
    rng=np.random.default_rng(seed); z=np.zeros((n,n),'f4'); f=n*p
    def stamp(cx,cy,r,h,shape):
        k=int(np.ceil(r/p*1.6)); x0=max(0,int(cx/p)-k);x1=min(n,int(cx/p)+k+1);y0=max(0,int(cy/p)-k);y1=min(n,int(cy/p)+k+1)
        if x1<=x0 or y1<=y0:return
        yy,xx=np.ogrid[y0:y1,x0:x1];x=(xx*p-cx)/r;y=(yy*p-cy)/r; a=np.hypot(x,y)
        if shape=='flat':v=np.clip((1-a)/.25,0,1)
        elif shape=='facet':v=np.clip(1-np.maximum(abs(x),abs(.5*x+.866*y)),0,1)
        else:v=np.sqrt(np.clip(1-a*a,0,1))
        np.maximum(z[y0:y1,x0:x1],h*v,out=z[y0:y1,x0:x1])
    if kind=='lattice':
        d=rng.uniform(25,65)
        # Cap large FOV cost without changing period: render via modular coordinates.
        yy,xx=np.ogrid[:n,:n];x=(xx*p+d/2)%d-d/2;y=(yy*p+d/2)%d-d/2;return (rng.uniform(3,12)*np.sqrt(np.clip(1-(x*x+y*y)/(d*.27)**2,0,1))).astype('f4')
    count=int(np.clip(100*(f/1024)**2,25,350));theta=rng.uniform(0,2*np.pi);sep=rng.uniform(7,38)
    for j in range(count):
        x,y=rng.uniform(0,f,2);r=rng.uniform(4,28);h=rng.uniform(2,20);shape='flat' if kind=='flat_particles' or (kind=='mixed_boundary' and y>f*.5) else 'facet' if kind=='faceted' else 'round'
        stamp(x,y,r,h,shape)
        if kind=='intrinsic_pairs':stamp(x+sep*np.cos(theta),y+sep*np.sin(theta),r*rng.uniform(.65,1.1),h*rng.uniform(.65,1.),shape)
    return z

def add_artifacts(ideal,p,seed,mode):
    # Identical random draws across matched classes. Feedback is signal-dependent.
    rng=np.random.default_rng(seed); n,m=ideal.shape; c=twin.sample_confounders(seed);rate=twin.sample_line_rate_hz(seed,p)
    if mode==0:return ideal.copy(),ideal.copy()
    if mode==2:c=replace(c,sensor_noise_nm=c.sensor_noise_nm*2.5,line_noise_nm=c.line_noise_nm*2.5,parachute_nm_per_px=max(.15,c.parachute_nm_per_px*.5))
    drop=c.parachute_nm_per_px*2/rate; off=twin._pink(rng,2*n,c.line_noise_nm).reshape(n,2);phase=rng.uniform(0,2*np.pi);freq=rng.uniform(20,100);amp=rng.uniform(.015,.12)*(2 if mode==2 else 1);drift=rng.uniform(-2,2)*(2 if mode==2 else 1);o=[]
    for j in range(2):
        q=twin._parachute(ideal,drop,j)+twin._background(c,n,m,j)+off[:,j,None]+c.sensor_noise_nm*rng.standard_normal((n,m)); x=np.arange(m);x=x[::-1] if j else x;t=(np.arange(n)[:,None]+.5*j+(x[None,:]+.5)/(2*m))/rate;q=q+amp*np.sin(2*np.pi*freq*t+phase)
        if mode==2:
            # Illustrative feedback ringing, scars, lateral drift and an artefact-only transition.
            ker=np.exp(-np.arange(16)/4)*np.sin(np.arange(16)*1.5);ker[0]=0; dx=np.diff(q,axis=1,prepend=q[:,:1]);q+=.15*nd.convolve1d(dx,ker[::-1] if j else ker,axis=1,mode='nearest',origin=-(len(ker)//2)+1)
            for y in rng.choice(n,max(1,n//80),replace=False):
                start=int(rng.integers(0,m));q[y,start:min(m,start+m//5)]+=rng.uniform(-1,1)
            q=nd.map_coordinates(q,[np.broadcast_to(np.arange(n)[:,None],q.shape),np.broadcast_to(np.arange(m)[None,:]+drift*np.arange(n)[:,None]/n,q.shape)],order=1,mode='nearest');q[n//2:]+=rng.uniform(-.7,.7)
        o.append(q.astype('f4'))
    return o

def qv(x):
    x=np.asarray(x);return np.percentile(x,[10,50,90]) if x.size else np.zeros(3)

def tile_features(z,p):
    # No future rows: called only on an already acquired block. Sharp-feature envelope,
    # peak width-height, narrow valleys, common facet/gradient modes and replica voting.
    z=np.asarray(z,float); z=z-np.median(z); sm=nd.gaussian_filter(z,.65); h=max(np.ptp(sm),EPS); gy,gx=np.gradient(sm,p); lap=nd.laplace(sm)/p**2; mag=np.hypot(gx,gy)
    peak=(sm==nd.maximum_filter(sm,size=5))&(sm>np.percentile(sm,75)); peak[:3]=False;peak[-3:]=False;peak[:,:3]=False;peak[:,-3:]=False
    coords=np.argwhere(peak); vals=[]; patches=[]
    # strongest reliably resolved summits, not arbitrary means of all objects
    if len(coords):coords=coords[np.argsort(sm[tuple(coords.T)])[-48:]]
    for y,x in coords:
        a=sm[y-3:y+4,x-3:x+4]; base=np.min(a); height=a[3,3]-base
        if height<max(.035,.025*h):continue
        xx=a[3]; yy=a[:,3]; widths=[]
        for frac in (.2,.4,.6,.8,.95):
            widths.extend([np.sum(xx>=base+frac*height)*p,np.sum(yy>=base+frac*height)*p])
        curx=(2*a[3,3]-a[3,2]-a[3,4])/p**2;cury=(2*a[3,3]-a[2,3]-a[4,3])/p**2
        vals.append([height,curx,cury,*widths,np.mean(a>=base+.95*height),np.mean(abs(a[:,3]-a[3,:]))/height]);patches.append(((a-base)/height).ravel())
    v=np.asarray(vals).reshape(-1,15) if vals else np.empty((0,15)); sharp=np.sort(v[:,1]+v[:,2])[-max(1,len(v)//4):] if len(v) else []
    gradmask=mag>np.percentile(mag,80); ang=np.arctan2(gy[gradmask],gx[gradmask])%np.pi; hist=np.histogram(ang,bins=12,range=(0,np.pi))[0].astype(float);hist/=max(1,hist.sum())
    # Phase-normalized high-pass correlation across tiles permits merged shoulder evidence.
    hp=sm-nd.gaussian_filter(sm,2);fft=np.fft.rfft2(hp,s=(2*z.shape[0],2*z.shape[1]));ac=np.fft.fftshift(np.fft.irfft2(abs(fft)**2,s=(2*z.shape[0],2*z.shape[1])));cy,cx=np.array(ac.shape)//2;ac/=max(ac[cy,cx],EPS)
    return np.r_[h,*qv(mag),*qv(lap),np.mean(mag<.02*h/p),np.mean(sm<np.percentile(sm,10)+.02*h),len(v)/z.size,*qv(sharp),*(np.percentile(v,[10,50,90],axis=0).ravel() if len(v) else np.zeros(45)),hist,np.std(patches,axis=0).mean() if patches else 0],ac

def features(t,r,p):
    # Raw, conservative corrected, residual trace/retrace; no exact clean reference.
    X=line.extract(t,r,p); a=(t+r)/2; lev,off,slope=line.level(a); b=(t-r)/2; residual=line.level(b)[0]; n,m=a.shape
    rows=[];end=[]; forward_bank=None
    for stop in list(range(STEP,n,STEP))+[n]:
        start=max(0,stop-64); raw=a[start:stop]; clean=lev[start:stop];res=residual[start:stop]; blocks=[]; acs=[]
        for q in np.array_split(clean,4,axis=1):
            v,ac=tile_features(q,p);blocks.append(v);acs.append(ac)
        B=np.stack(blocks); A=np.stack(acs);cy,cx=np.array(A.shape[1:])//2;yy,xx=np.ogrid[:A.shape[1],:A.shape[2]];d=np.hypot((yy-cy)*p,(xx-cx)*p);mask=(d>=5)&(d<=40)&(abs(yy-cy)<clean.shape[0]*.65)&(abs(xx-cx)<clean.shape[1]/8)&((yy>cy)|((yy==cy)&(xx>cx)))
        avg=np.median(A,axis=0);localmax=(avg==nd.maximum_filter(avg,size=3));score=np.where(mask&localmax,avg,-1);j=np.unravel_index(np.argmax(score),score.shape);valid=score[j]>0; votes=A[:,j[0],j[1]] if valid else np.zeros(4)
        # Compare adjacent row profiles within each x strip: common discontinuity, not only line mean.
        dx=np.diff(clean,axis=1);dy=np.diff(clean,axis=0);c=np.array_split(dy,8,axis=1);jumps=np.stack([np.sqrt(np.mean(q*q,axis=1)) for q in c],axis=1);jm=np.median(jumps,axis=1); spread=np.median(abs(jumps-jm[:,None]),axis=1)
        # Abrupt within-structure width change proxy: count contiguous raised runs and edge widths, per row.
        threshold=np.quantile(clean,.75,axis=1);maskr=clean>threshold[:,None]; runs=np.sum(np.diff(maskr.astype(int),axis=1)==1,axis=1);width=np.sum(maskr,axis=1)*p/np.maximum(runs,1);wdelta=np.diff(width)
        # Relative geometry fingerprint versus healthy earlier patches under hypothesized tip broadening.
        bank=lev[:min(start,64)];forward=[]
        if start>=64:
            target=np.quantile(clean,np.linspace(.05,.95,19))
            if forward_bank is None:
                forward_bank=[]
                # Fixed initial reference, only once the first 64 rows are fully acquired.
                bank=lev[:64]
                for radius in (2,10,25):
                    k=min(9,max(1,int(radius/p/3))); yy0,xx0=np.ogrid[-k:k+1,-k:k+1];struct=-(xx0*xx0+yy0*yy0)*p*p/(2*radius);pred=nd.grey_dilation(bank,structure=struct);forward_bank.append(np.quantile(pred,np.linspace(.05,.95,19)))
            forward=[np.mean(abs(q-target)) for q in forward_bank]
        else:forward=[0]*3
        rows.append(np.r_[np.median(B,axis=0),np.min(B,axis=0),np.max(B,axis=0),np.std(B,axis=0),float(valid),(j[1]-cx)*p if valid else 0,(j[0]-cy)*p if valid else 0,score[j] if valid else 0,*qv(votes),np.mean(votes>.1),*qv(jm),*qv(spread),np.max(jm),*qv(width),*qv(abs(wdelta)),*qv(np.std(raw,axis=1)),*qv(np.std(res,axis=1)),*qv(np.diff(off[start:stop])),*forward,float(start>=64)])
        end.append(stop-1)
    B=np.asarray(rows,'f4'); E=np.asarray(end);ref=B[0];D=np.column_stack([B,B-ref,line.rolling(B,4),np.vstack([np.zeros_like(B[:1]),np.diff(B,axis=0)])]);D=np.nan_to_num(D,nan=0,posinf=0,neginf=0).astype('f4');return X,D,E

def summ(X,D):
    # keep legacy line representation, expert branch and temporal step/ramp evidence separate
    def shape(v):
        ref=v[:max(1,len(v)//8)].mean(0);tail=v[-max(1,len(v)//4):].mean(0); j=np.diff(v,axis=0);return np.r_[ref,tail,tail-ref,np.mean(v,0),np.std(v,0),np.percentile(v,[10,90],axis=0).ravel(),np.max(abs(j),axis=0)]
    return np.r_[shape(X[::32]),shape(D)] .astype('f4')

def targets(schedule):
    T=[]
    for s in schedule:
        a=s.second_apex or (0,0,0,0); dx,dy,dz,r=a;d=np.hypot(dx,dy);T.append([s.radius_nm,s.plateau_radius_nm,float(s.second_apex is not None),d,(dx*dx-dy*dy)/max(d*d,EPS),2*dx*dy/max(d*d,EPS),dz,r,float(bool(s.debris_lobes))])
    return np.array(T,'f4')

def save(path,t,r,p,y,c,T,delta=None):
    X,D,E=features(t,r,p);S=summ(X,D); tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,X=X,D=D,E=E,S=S,y=y,c=c,T=T,delta=np.zeros((len(E),2)) if delta is None else delta,p=p);tmp.replace(path)

def sim_group(task):
    group,n,p,folder,noise_modes=task; rng=np.random.default_rng(62000+group); kind=SURF[group%len(SURF)];seed=62000+group; paths=[folder/f'g{group:04d}_c{c}_n{m}.npz' for c in range(5) for m in noise_modes];
    if all(q.exists() for q in paths):return paths
    with threadpool_limits(limits=1):
        z=hard_surface(kind,n,p,seed); clean=twin.dilate_rows(z,[tips.TipState()]*n,p); ideals=[]
        for c,kind0 in enumerate(KINDS):
            schedule,meta=tips.sample_tip_schedule(kind0,seed=int(rng.integers(2**31)),pixel_size_nm=p,n_lines=n); ideal=clean if c==0 else twin.dilate_rows(z,schedule,p)+np.array([s.z_offset_nm for s in schedule])[:,None]; onset=meta['onset_line'];label=np.where((np.arange(n)>=onset)&(c>0),c,0);T=targets(schedule);delta=ideal-clean;end=np.array(list(range(STEP,n,STEP))+[n])-1;R=np.array([[np.mean(abs(delta[max(0,e-63):e+1])),np.sqrt(np.mean(delta[max(0,e-63):e+1]**2))] for e in end]);
            for mode in noise_modes:
                path=folder/f'g{group:04d}_c{c}_n{mode}.npz'
                if not path.exists():
                    t,r=add_artifacts(ideal,p,seed+991,mode);save(path,t,r,p,c,label,T,R)
    return paths

def project_task(task):
    row,truth,path,engine,downloads=task
    if not path.exists():
        with threadpool_limits(limits=1):
            sys.path.insert(0,str(downloads/'V6_Research_Prototype'));sys.path.insert(0,str(Path.cwd()));line.init(engine,downloads);t,r,p=line.READER.read_maps({k:v for k,v in row.items() if not pd.isna(v)});c,T=truth;assert len(c)==len(t);save(path,t,r,p,int(row['label']),c,T)
    return path

def load(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

def clf(x,y,jobs,trees):
    return ExtraTreesClassifier(n_estimators=trees,min_samples_leaf=3,max_features=.4,class_weight='balanced',n_jobs=jobs,random_state=61).fit(x,y)
def probs(m,x):
    q=np.zeros((len(x),5));q[:,m.classes_.astype(int)]=m.predict_proba(x);return q

def reg(x,y,jobs,trees):
    if y.ndim==2 and y.shape[1]==1:y=y.ravel()
    return ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=4,max_features=.5,n_jobs=jobs,random_state=61).fit(x,y)

def train_predict(train,test,a,synthetic=None):
    # Scan classifier and separate causal active-state classifier. Geometry targets are conditional.
    S=np.stack([v['S'] for v in train]); y=np.array([int(v['y']) for v in train]); Q=probs(clf(S,y,a.jobs,a.trees),np.stack([v['S'] for v in test]));
    def line_rows(v):
        e=v['E'];return np.column_stack([v['X'][e],v['D']])
    F=np.concatenate([line_rows(v) for v in train]);c=np.concatenate([v['c'][v['E']] for v in train]); T=np.concatenate([v['T'][v['E']] for v in train]);m=clf(F,c,a.jobs,a.trees);P=[];G=[];QQ=[]
    models={};
    for k,cols in [(1,[0]),(2,[0,1]),(3,[3,4,5,6,7])]:
        ix=c==k
        if ix.sum()>=5:models[k]=(cols,reg(F[ix],T[ix][:,cols],a.jobs,a.trees))
    residual_model=None
    if synthetic:
        fx=np.concatenate([line_rows(v) for v in synthetic]);rt=np.concatenate([v['delta'] for v in synthetic]);ct=np.concatenate([v['c'][v['E']] for v in synthetic]);scale=np.maximum(np.percentile(rt,90,axis=0),.05);residual_model=reg(fx,np.column_stack([np.eye(5)[ct],np.clip(rt/scale,0,3)*.35]),a.jobs,a.trees)
    for v in test:
        f=line_rows(v);q=probs(m,f);e=v['E'];idx=np.searchsorted(e,np.arange(len(v['c'])),side='right')-1;pp=np.zeros((len(idx),5));pp[:,0]=1;ok=idx>=0;full=np.column_stack([v['X'][ok],v['D'][idx[ok]]]);pp[ok]=probs(m,full);
        if residual_model is not None:
            q2=np.clip(residual_model.predict(f)[:,:5],0,1);q2/=np.maximum(q2.sum(1,keepdims=True),EPS);q=(q+q2)/2
            q2=np.clip(residual_model.predict(full)[:,:5],0,1);q2/=np.maximum(q2.sum(1,keepdims=True),EPS);pp[ok]=(pp[ok]+q2)/2
        P.append(pp);QQ.append(np.r_[np.prod(1-np.clip(q[:,1:].sum(1),0,.999))**(1/len(q)),np.max(q[:,1:],axis=0)]);geo=np.zeros((len(e),9));geo[:,0]=2;geo[:,2]=q[:,3];geo[:,8]=q[:,4];
        for k,(cols,r) in models.items():
            pred=np.asarray(r.predict(f)).reshape(len(f),len(cols));
            if k==1:geo[:,0]+=q[:,1]*(pred[:,0]-2)
            elif k==2:geo[:,0]+=q[:,2]*(pred[:,0]-2);geo[:,1]=pred[:,1]
            else:geo[:,cols]=pred
        G.append(geo)
    QQ=np.array(QQ);QQ/=QQ.sum(1,keepdims=True);return Q,QQ,P,G,residual_model

def alarm_rule(P,y,on):return line.calibrate(np.stack([p[:,1:].sum(1) for p in P]),np.asarray(y),np.asarray(on),.1)
def noise_ablation(a,sim,sm):
    te=[v for v,r in zip(sim,sm) if r['group']%5==0];rr=[r for r in sm if r['group']%5==0];out=[]
    for name,allowed in [('clean_training',[0]),('all_noise_training',a.noise)]:
        tr=[v for v,r in zip(sim,sm) if r['group']%5!=0 and r['mode'] in allowed]
        if not tr:continue
        q,u,P,G,_=train_predict(tr,te,a,tr);r=pd.DataFrame(rr);r['training']=name;r['prediction']=((q+u)/2).argmax(1);r['correct']=r.prediction==r.label;r['alarm_at_fixed_05']=line.alarm(np.stack([x[:,1:].sum(1) for x in P]),(1.,.5,16));out.append(r)
    stress=pd.concat(out,ignore_index=True);stress.to_csv(a.out/'noise_stress.csv',index=False)
    report=stress.groupby(['training','mode']).correct.agg(['mean','count']).reset_index();healthy=stress[stress.label==0].assign(false_alarm=lambda x:x.alarm_at_fixed_05>=0).groupby(['training','mode']).false_alarm.agg(['mean','count']).reset_index();report.to_csv(a.out/'noise_accuracy.csv',index=False);healthy.to_csv(a.out/'noise_healthy_false_alarm.csv',index=False);print(report.to_string(index=False),flush=True);print(healthy.to_string(index=False),flush=True)

def evaluate(a,project,d,sim,sm):
    noise_ablation(a,sim,sm)
    rows=[]; lr=[]; geo=[]; onset=[]; y=d.label.to_numpy(int);on=d.onset.to_numpy(int);splits=g.split(d,np.arange(len(d)),3,61)
    # Fixed synthetic-only branch fit once; fold-local pooling and calibration.
    sq,su,sp,sg,_=train_predict(sim,project,a,sim)
    for fold,(itr,ite) in enumerate(splits,1):
        print('Challenge fold',fold,flush=True);tr=[project[i] for i in itr];te=[project[i] for i in ite];q,u,P,G,_=train_predict(sim+tr,te,a,sim); rule=alarm_rule([sp[i] for i in itr],y[itr],on[itr]);alarms=line.alarm(np.stack([sp[i][:,1:].sum(1) for i in ite]),rule)
        for j,i in enumerate(ite):
            for arm,prob in [('synthetic_direct',sq[i]),('synthetic_physics',su[i]),('synthetic_equal',(sq[i]+su[i])/2),('pooled_direct',q[j]),('pooled_physics',u[j]),('pooled_equal',(q[j]+u[j])/2)]:rows.append(dict(scan_id=d.scan_id[i],fold=fold,true=y[i],arm=arm,prediction=int(prob.argmax()),**{f'p{k}':prob[k] for k in range(5)}))
            # Causal synthetic-only probabilities calibrated on training challenge folds.
            p=sp[i];lr.extend(dict(scan_id=d.scan_id[i],fold=fold,line=k,true=int(project[i]['c'][k]>0),prob=float(1-p[k,0]),**{f'p{c}':p[k,c] for c in range(5)}) for k in range(len(p)));onset.append(dict(scan_id=d.scan_id[i],fold=fold,label=y[i],onset=on[i],alarm=alarms[j]));
            for j0,e in enumerate(project[i]['E']):geo.append(dict(scan_id=d.scan_id[i],line=e,true_class=project[i]['c'][e],**{f'true_{k}':project[i]['T'][e,k] for k in range(9)},**{f'pred_{k}':sg[i][j0,k] for k in range(9)}))
    R=pd.DataFrame(rows)
    legacy=Path(__file__).with_name('legacy_oof.csv'); cols=[f'p{k}' for k in range(5)]
    if legacy.exists():
        old=pd.read_csv(legacy); merged=[]
        base=R[R.arm=='synthetic_equal'].set_index('scan_id').sort_index()
        for arm,oo in old.groupby('arm'):
            oo=oo.set_index('scan_id').sort_index();assert oo.index.equals(base.index) and np.array_equal(oo.true,base.true)
            # Only fixed OOF fusion, no threshold or weight selected on these scans.
            for name,prob in [(arm,oo[cols].to_numpy()),(arm+'_plus_new',(oo[cols].to_numpy()+base[cols].to_numpy())/2)]:
                z=base.copy();z['arm']=name;z[cols]=prob;z['prediction']=prob.argmax(1);merged.append(z.reset_index())
        R=pd.concat([R,*merged],ignore_index=True)
    R.to_csv(a.out/'predictions.csv',index=False);metrics=[]
    for arm,v in R.groupby('arm'):
        cm=confusion_matrix(v.true,v.prediction,labels=range(5));metrics.append(dict(arm=arm,accuracy=(v.true==v.prediction).mean(),macro_f1=f1_score(v.true,v.prediction,average='macro'),**{f'recall_{i}':cm[i,i]/cm[i].sum() for i in range(5)}));pd.DataFrame(cm).to_csv(a.out/(arm+'_confusion.csv'),index=False)
    pd.DataFrame(metrics).to_csv(a.out/'comparison.csv',index=False);print(pd.DataFrame(metrics).to_string(index=False));p=pd.DataFrame(lr);p.to_csv(a.out/'line_probabilities.csv.gz',index=False);o=pd.DataFrame(onset);o.to_csv(a.out/'onset.csv',index=False);st=line.stats(o.label.to_numpy(),o.onset.to_numpy(),o.alarm.to_numpy());st.update(line_auc=roc_auc_score(p.true,p.prob),line_accuracy=np.mean(p.true==(p.prob>=.5)),line_balanced_accuracy=balanced_accuracy_score(p.true,p.prob>=.5));(a.out/'onset_metrics.json').write_text(json.dumps(st,indent=2));gd=pd.DataFrame(geo);gd.to_csv(a.out/'geometry.csv.gz',index=False);gm=[]
    for k,name,classes in [(0,'primary_radius_nm',[1,2]),(1,'plateau_radius_nm',[2]),(3,'second_separation_nm',[3]),(6,'second_dz_nm',[3]),(7,'second_radius_nm',[3])]:
        v=gd[gd.true_class.isin(classes)];gm.append(dict(parameter=name,n=len(v),mae=np.mean(abs(v[f'true_{k}']-v[f'pred_{k}']))))
    v=gd[gd.true_class==3];a0=np.arctan2(v.true_5,v.true_4);a1=np.arctan2(v.pred_5,v.pred_4);gm.append(dict(parameter='axis_angle_deg_mod180',n=len(v),mae=np.mean(abs(np.angle(np.exp(1j*(a0-a1)))))*90/np.pi));pd.DataFrame(gm).to_csv(a.out/'geometry_metrics.csv',index=False)
    st['scan_binary_accuracy']=float(np.mean((o.label>0)==(o.alarm>=0)));st['scan_auc_peak_probability']=float(roc_auc_score(o.label>0,p.groupby('scan_id').prob.max().reindex(o.scan_id)));(a.out/'onset_metrics.json').write_text(json.dumps(st,indent=2));print(st,flush=True)
    with zipfile.ZipFile(a.out/'Physics_Noise_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.is_file() and f.suffix!='.zip':z.write(f,f.name)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--groups',type=int,default=15);p.add_argument('--jobs',type=int,default=4);p.add_argument('--trees',type=int,default=48);p.add_argument('--size',type=int,default=1024);p.add_argument('--pitch',type=float,nargs='+',default=[1.,5.]);p.add_argument('--noise',type=int,nargs='+',default=[0,1,2]);p.add_argument('--geometry',type=Path);p.add_argument('--v7',type=Path,default=L/'V7_350');p.add_argument('--engine',type=Path,default=H/'Downloads/AFM_V51');p.add_argument('--downloads',type=Path,default=H/'Downloads');p.add_argument('--out',type=Path,default=L/'AFM_Physics_Noise');p.add_argument('--synthetic-only',action='store_true');a=p.parse_args();assert a.groups>=6 and a.size>=64 and a.size%16==0 and all(m in [0,1,2] for m in a.noise)
    if not a.synthetic_only:
        if a.size!=1024:raise SystemExit('Challenge comparison requires --size 1024')
        g.find_truth(a);assert (a.v7/'selected_scans.csv').is_file(), 'Missing V7 manifest';sys.path.insert(0,str(a.downloads/'V6_Research_Prototype'));sys.path.insert(0,str(Path.cwd()));line.init(a.engine,a.downloads)
    a.out.mkdir(parents=True,exist_ok=True);sig=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10];cache=a.out/f'cache_{sig}_{a.size}_{"_".join(map(str,a.pitch))}';cache.mkdir(exist_ok=True);(a.out/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2));tasks=[(i,a.size,a.pitch[i%len(a.pitch)],cache,a.noise) for i in range(a.groups)];paths=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,v in enumerate(pool.map(sim_group,tasks),1):paths.extend(v);print(f'Matched group {i}/{a.groups}: {len(v)} conditions',flush=True)
    sim=[load(q) for q in paths];sm=[dict(group=int(q.stem.split('_')[0][1:]),label=int(q.stem.split('_')[1][1:]),mode=int(q.stem.split('_')[2][1:])) for q in paths];
    if a.synthetic_only:
        noise_ablation(a,sim,sm);return
    if a.size!=1024:raise SystemExit('Challenge comparison requires --size 1024')
    truth=g.load_truth(g.find_truth(a));d=pd.read_csv(a.v7/'selected_scans.csv',dtype={'scan_id':str,'group':str});d=d[(d.dataset=='project')&(d.split=='train')].reset_index(drop=True);assert len(d)==150;tasks=[(r,truth[r['scan_id']],cache/('project_'+r['scan_id']+'.npz'),a.engine,a.downloads) for r in d.to_dict('records')];
    # Reader lives in user's existing prototype directory. Preflight before extraction.
    sys.path.insert(0,str(a.downloads/'V6_Research_Prototype'));sys.path.insert(0,str(Path.cwd()));line.init(a.engine,a.downloads);project=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,q in enumerate(pool.map(project_task,tasks),1):project.append(load(q));print(f'Challenge {i}/150',flush=True)
    evaluate(a,project,d,sim,sm)
if __name__=='__main__':main()
