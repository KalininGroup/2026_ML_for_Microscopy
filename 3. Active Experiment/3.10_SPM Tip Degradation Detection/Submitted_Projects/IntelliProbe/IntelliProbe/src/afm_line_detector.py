#!/usr/bin/env python3
"""Causal line-resolution AFM onset detector, challenge-training group CV only.
Requires existing v6_full reader and V7_350 manifest. No synthetic regeneration.
All 1024 probabilities are evaluated; training uses every fourth line by default.
No true onset is used by feature extraction or inference.
"""
import argparse, hashlib, json, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import ndimage as ndi, signal
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import joblib

H=Path.home(); EPS=1e-6; READER=None

def rms(z): return np.sqrt(np.mean(z*z,axis=1))
def cor(a,b):
    a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True)
    return (a*b).mean(1)/(rms(a)*rms(b)+EPS)
def rolling(x,k):
    c=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0,dtype=np.float64)])
    end=np.arange(1,len(x)+1); start=np.maximum(0,end-k)
    return (c[end]-c[start])/(end-start)[:,None]
def level(x):
    u=np.linspace(-1,1,x.shape[1]); mean=x.mean(1); slope=(x@u)/(u@u)
    return x-mean[:,None]-slope[:,None]*u,mean,slope

def extract(t,r,p):
    t=np.asarray(t,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
    if t.ndim!=2 or t.shape!=r.shape or t.shape[1]<16 or not np.isfinite(t).all() or not np.isfinite(r).all() or p<=0: raise ValueError('Invalid trace/retrace/pitch')
    # Each row has independent levelling; no later rows enter calculations.
    a,offset,slope=level((t+r)/2); b,_,_=level(t-r); h=np.quantile(a,.95,axis=1)-np.quantile(a,.05,axis=1)
    scale=np.maximum(h,0.02); g=np.diff(a,axis=1)/p; c=np.diff(g,axis=1)/p
    # Rowwise frequency and horizontal autocorrelation preserve lateral evidence.
    power=abs(np.fft.rfft(a,axis=1))**2; power[:,0]=0; total=power.sum(1)+EPS
    f=np.fft.rfftfreq(a.shape[1],p)
    bands=[power[:,(f>=lo)&(f<hi)].sum(1)/total for lo,hi in [(0,.01),(.01,.03),(.03,.08),(.08,.2),(.2,10)]]
    ac=np.fft.irfft(power,n=a.shape[1],axis=1); ac/=np.maximum(ac[:,:1],EPS)
    lo=max(2,int(np.ceil(5/p)));hi=min(a.shape[1]//3,int(np.floor(70/p))+1)
    if hi>lo:
        s=ac[:,lo:hi]; ix=np.argmax(s,axis=1); strength=s[np.arange(len(a)),ix]; lag=(ix+lo)*p
        # local rather than origin shoulder peak
        pk=(ac[:,lo:hi]>ac[:,lo-1:hi-1])&(ac[:,lo:hi]>=ac[:,lo+1:hi+1]); pv=np.where(pk,s,-1); jj=pv.argmax(1); peak=pv[np.arange(len(a)),jj]; pl=np.where(peak>-1,(jj+lo)*p,0)
    else: strength=lag=peak=pl=np.zeros(len(a))
    # Local extrema, slope/curvature and trace-retrace consistency.
    sm=ndi.gaussian_filter1d(a,max(.5,1/p),axis=1); dg=np.diff(sm,axis=1)
    maxima=(dg[:,:-1]>0)&(dg[:,1:]<=0); minima=(dg[:,:-1]<0)&(dg[:,1:]>=0)
    qg=np.quantile(abs(g),.9,axis=1); qc=np.quantile(abs(c),.9,axis=1)
    noise=rms(b)/2
    prev=np.vstack([a[:1],a[:-1]]); diff=a-prev
    F=np.column_stack([h,rms(a),qg,qc,rms(g),rms(c),qg/scale,qc/scale,noise,noise/scale,cor(t,r),cor(np.diff(t,axis=1),np.diff(r,axis=1)),slope,abs(slope)/scale,np.r_[0,np.diff(offset)],rms(diff)/scale,cor(a,prev),maxima.mean(1),minima.mean(1),(abs(g)<(.05*scale[:,None]/p)).mean(1),np.mean((a/scale[:,None])**3,axis=1),strength,lag,peak,pl,*bands])
    # Fixed initial reference, built incrementally up to 64 acquired rows.
    ref=rolling(F,64)
    if len(ref)>64: ref[64:]=ref[63]
    M4=rolling(F,4); M16=rolling(F,16); M64=rolling(F,64)
    # Rolling variation and difference from early normal morphology. No future information.
    std16=np.sqrt(np.maximum(0,rolling(F*F,16)-M16*M16))
    D=np.column_stack([F,M4,M16,M64,F-ref,M4-ref,M16-ref,M16-M64,std16,np.full(len(F),p)])
    return np.nan_to_num(D,nan=0.,posinf=0.,neginf=0.).astype('f4')

def init(engine,downloads):
    global READER
    import v6_full
    READER,*_=v6_full.modules(engine,downloads)
def task(args):
    row,path=args
    if not path.exists():
        t,r,p=READER.read_maps({k:v for k,v in row.items() if not pd.isna(v)})
        with threadpool_limits(limits=1): X=extract(t,r,float(p))
        if X.shape[0]!=1024: raise ValueError('Expected 1024 lines')
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,x=X);tmp.replace(path)
    with np.load(path,allow_pickle=False) as z:return z['x']

def folds(d,ids,n,seed):
    return [(ids[u],ids[v]) for u,v in StratifiedGroupKFold(n,shuffle=True,random_state=seed).split(np.zeros(len(ids)),d.label.to_numpy()[ids],d.group.to_numpy()[ids])]
def fit(X,y,on,ids,jobs,step):
    lines=np.arange(0,X.shape[1],step); z=X[ids][:,lines].reshape(-1,X.shape[-1]); target=((y[ids,None]>0)&(lines[None,:]>=on[ids,None])).ravel()
    w=np.where(target,.5/max(1,target.sum()),.5/max(1,(~target).sum()))*len(target)
    with threadpool_limits(limits=jobs):
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=4,early_stopping=False,random_state=61).fit(z,target,sample_weight=w)
    return m

def predict(m,X,jobs):
    with threadpool_limits(limits=jobs):return m.predict_proba(X.reshape(-1,X.shape[-1]))[:,1].reshape(X.shape[:2])
def smooth(P,alpha):
    if alpha==1:return P
    return signal.lfilter([alpha],[1,alpha-1],P,axis=1,zi=(1-alpha)*P[:,:1])[0]
def alarm(P,rule):
    alpha,t,k=rule;Q=smooth(P,alpha); v=Q>=t
    if k>1:
        c=np.c_[np.zeros(len(P),dtype=int),np.cumsum(v,axis=1)];v=np.c_[np.zeros((len(P),k-1),bool),(c[:,k:]-c[:,:-k])==k]
    return np.where(v.any(1),v.argmax(1),-1)
def stats(y,on,a):
    deg=y>0;valid=deg&(a>=on)&(a>=0);pre=deg&(a>=0)&(a<on);miss=deg&(a<0);delay=a[valid]-on[valid]
    return dict(valid=int(valid.sum()),premature=int(pre.sum()),missed=int(miss.sum()),far=float((a[~deg]>=0).mean()),median_delay=float(np.median(delay)) if len(delay) else None,mean_penalized=float(np.where(valid,a-on,1024)[deg].mean()))
def calibrate(P,y,on,far):
    best=None
    for alpha in (1.,.4,.15):
        Q=smooth(P,alpha)
        for t in np.r_[np.arange(.30,.99,.025),1.000001]:
            for k in (1,4,8,16):
                a=alarm(Q,(1.,float(t),k));s=stats(y,on,a);key=(s['far']>far,s['mean_penalized'] if s['far']<=far else s['far'],s['mean_penalized']);rule=(alpha,float(t),k)
                if best is None or key<best[0]:best=(key,rule)
    return best[1]
def evaluate(d,X,a):
    y=d.label.to_numpy(int);on=d.onset.to_numpy(int);ids=np.arange(len(d));P=np.zeros(X.shape[:2]);rows=[];cal=[]
    for i,(tr,te) in enumerate(folds(d,ids,3,61),1):
        assert not set(d.group.iloc[tr])&set(d.group.iloc[te]);inner=np.zeros_like(P)
        for j,(u,v) in enumerate(folds(d,tr,2,90+i),1):
            print(f'Fold {i}/3 calibration {j}/2',flush=True);inner[v]=predict(fit(X,y,on,u,a.jobs,a.train_step),X[v],a.jobs)
        rule=calibrate(inner[tr],y[tr],on[tr],a.far);print(f'Fold {i}/3 training final fold model; rule={rule}',flush=True)
        P[te]=predict(fit(X,y,on,tr,a.jobs,a.train_step),X[te],a.jobs);aa=alarm(P[te],rule)
        cal.append(dict(fold=i,rule=json.dumps(rule),**stats(y[tr],on[tr],alarm(inner[tr],rule))))
        for idx,al in zip(te,aa):
            est=int(al)
            if al>=0:
                q=smooth(P[idx:idx+1,:al+1],rule[0])[0]; threshold=rule[1];
                while est>0 and q[est-1]>=threshold:est-=1
            rows.append(dict(scan_id=d.scan_id.iloc[idx],fold=i,true=y[idx],onset=on[idx],alarm=int(al),estimated_onset=est,peak_probability=float(P[idx].max())))
        print(stats(y[te],on[te],aa),flush=True)
    df=pd.DataFrame(rows);df.to_csv(a.out/'onset_predictions.csv',index=False);pd.DataFrame(cal).to_csv(a.out/'calibration.csv',index=False)
    s=stats(df.true.to_numpy(),df.onset.to_numpy(),df.alarm.to_numpy());s['scan_auc_peak_probability']=roc_auc_score(y>0,P.max(1));print(s,flush=True);pd.DataFrame([s]).to_csv(a.out/'comparison.csv',index=False)
    np.savez_compressed(a.out/'line_probabilities.npz',scan_ids=d.scan_id.to_numpy(str),lines=np.arange(X.shape[1]),probabilities=P)
    pd.DataFrame(dict(scan_id=np.repeat(d.scan_id.to_numpy(),X.shape[1]),line=np.tile(np.arange(X.shape[1]),len(d)),damage_probability=P.ravel())).to_csv(a.out/'line_probabilities.csv',index=False,float_format='%.6f')
    rule=calibrate(P,y,on,a.far);print('Training frozen deployment model',rule,flush=True);m=fit(X,y,on,ids,a.jobs,a.train_step);joblib.dump(dict(model=m,rule=rule,feature_count=X.shape[-1],note='Use extract on acquired prefix only; alarm uses actual line index.'),a.out/'line_model.joblib',compress=3)
    (a.out/'settings.json').write_text(json.dumps(dict(rule=rule,far_target=a.far,train_step=a.train_step,notes='Project training grouped CV; no official validation; probability at every acquired line; training samples every train_step lines; alarm uses causal persistence; estimated onset is backtracked threshold crossing; no synthetic augmentation.'),indent=2))
    with zipfile.ZipFile(a.out/'Line_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in a.out.iterdir():
            if f.suffix in ('.csv','.json'):z.write(f,f.name)
    print(a.out/'Line_Results.zip',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--v7',type=Path,default=H/'AFM_Local/V7_350');ap.add_argument('--engine',type=Path,default=H/'Downloads/AFM_V51');ap.add_argument('--downloads',type=Path,default=H/'Downloads');ap.add_argument('--out',type=Path,default=H/'AFM_Local/AFM_Line_Detector');ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--train-step',type=int,default=4);ap.add_argument('--far',type=float,default=.1);a=ap.parse_args()
    if a.jobs<1 or a.train_step<1 or not 0<=a.far<1:ap.error('Invalid parameters')
    a.out.mkdir(parents=True,exist_ok=True);d=pd.read_csv(a.v7/'selected_scans.csv',dtype={'scan_id':str,'group':str});d=d[d.dataset=='project'].reset_index(drop=True);assert len(d)==150 and d.scan_id.is_unique and (d.split=='train').all()
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12];cache=a.out/('cache_'+code);cache.mkdir(exist_ok=True);tasks=[(r,cache/(r['scan_id']+'.npz')) for r in d.to_dict('records')];xx=[]
    with ProcessPoolExecutor(max_workers=a.jobs,initializer=init,initargs=(a.engine,a.downloads)) as pool:
        for i,x in enumerate(pool.map(task,tasks),1):xx.append(x);print(f'Project {i}/150: {d.scan_id.iloc[i-1]}',flush=True)
    evaluate(d,np.stack(xx),a)
if __name__=='__main__':main()
