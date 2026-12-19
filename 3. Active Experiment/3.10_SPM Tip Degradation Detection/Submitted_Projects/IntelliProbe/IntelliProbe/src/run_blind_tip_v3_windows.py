#!/usr/bin/env python3
"""Progressive blind tip-envelope estimation on the transferred AFM dataset.
Finite-support, sampled Villarrubia-style contact constraints. Noise tolerance
is heuristic; the envelope is an upper bound only under stated ideal assumptions.
No geometry targets, class labels or future scan lines enter extraction.
Run in the INNER AFM_Windows_Transfer directory, after the original preflight.
"""
import argparse, hashlib, json, sys, zipfile, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score
from threadpoolctl import threadpool_limits
import joblib
ROOT=Path(__file__).resolve().parent
D=ROOT/'Downloads'; P=D/'V6_Research_Prototype'; PILOT=P/'AFM_Physics_Noise_Pilot'; L=ROOT/'AFM_Local'; ENG=D/'AFM_V51'
sys.path[:0]=[str(PILOT),str(P),str(ENG),str(D)]
STEP=64; WINDOW=192; FIRST=127; HALF_NM=48.; SITES=16; PASSES=4; MAX_CONTACTS=192
COLS=[f'p{i}' for i in range(5)]
G={0:'primary_radius_nm',1:'plateau_radius_nm',3:'secondary_separation_nm',4:'axis_cos2',5:'axis_sin2',6:'secondary_dz_nm',7:'secondary_radius_nm'}
CONDITIONS={0:[1,2],1:[2],3:[3],4:[3],5:[3],6:[3],7:[3]}
RAW_NAMES=['radius_nm','plateau_radius_nm','separation_nm','axis_cos2','axis_sin2','dz_nm','secondary_radius_nm','radius_fit_error_nm','secondary_prominence_nm','mean_depth_nm','rms_depth_nm','flat_fraction','width_1nm','width_2nm','width_4nm','width_8nm','anisotropy_4nm','edge_contact','candidate_count','constraint_sites','skip_fraction','tolerance_nm','local_relief_nm','effective_pitch_nm']

from btr_v3_core import btr, fit_candidates, COMPILED

@lru_cache(maxsize=32)
def templates(p,h):
    a=np.arange(-h,h+1)*p;rr=np.hypot(a[:,None],a[None,:]);mask=(rr>0)&(rr<=max(3*p,18.))
    r=rr[mask];R,Q=np.meshgrid(np.arange(2.,46.,2.),np.arange(0.,21.,2.),indexing='ij');R=R.ravel();Q=Q.ravel();angle=np.deg2rad(15.)
    def depth(x):
        t=R[:,None]*np.cos(angle);cap=R[:,None]-np.sqrt(np.maximum(R[:,None]**2-np.minimum(x,t)**2,0));return cap+np.maximum(x-t,0)/np.tan(angle)
    prof=np.maximum(depth(r[None,:])-depth(Q[:,None]),0)
    return rr,mask,R,Q,np.minimum(prof,12.).astype('f4')

def geometry(U,p,tol,used,skip,relief):
    h=len(U)//2;rr,mask,R,Q,prof=templates(float(p),h);depth=-U;finite=np.isfinite(depth)
    # Detect isolated near-apex maxima, excluding connected flat apex and ridges
    # without a significant saddle. These are candidates, not guaranteed apexes.
    peak=(U>=nd.maximum_filter(U,3)-1e-6)&(rr>=max(5.,2*p))&(rr<=45.)&(depth<=6.)&finite
    ids=np.argwhere(peak);best=None;count=0
    if used and len(ids):
        for yy,xx in ids:
            dy,dx=yy-h,xx-h;sep=np.hypot(dy,dx)*p
            if sep<=0:continue
            n=max(5,int(np.hypot(dy,dx)*4));f=np.linspace(0,1,n);path=nd.map_coordinates(U,[h+dy*f,h+dx*f],order=1)
            prom=float(U[yy,xx]-path.min())
            if prom<=max(.25,tol):continue
            count+=1;score=prom-.25*depth[yy,xx]
            if best is None or score>best[0]:best=(score,sep,dx,dy,float(depth[yy,xx]),prom,yy,xx)
    sep=cos=sin=dz=r2=prom=np.nan
    if best is not None:
        _,sep,dx,dy,dz,prom,yy,xx=best;cos=(dx*dx-dy*dy)/(dx*dx+dy*dy);sin=2*dx*dy/(dx*dx+dy*dy)
        a=np.arange(-h,h+1)*p;d2=(a[:,None]-(yy-h)*p)**2+(a[None,:]-(xx-h)*p)**2;dd=depth-dz;ok=(d2>0)&(d2<=max(3*p,6.)**2)&(dd>max(.15,tol/2))&(dd<=5.)
        if ok.sum()>=3:r2=float(np.median(d2[ok]/(2*dd[ok])))
    # Fit circular primary apex only to its local reconstructed envelope, not the image.
    # Exclude vicinity of an inferred secondary; clipped depth makes distant tip
    # support less influential. A broad unconstrained bound is explicitly missing.
    y=np.minimum(depth[mask],12.);r=rr[mask];ok=np.isfinite(y)
    if np.isfinite(sep):ok&=r<=max(2*p,min(18.,.48*sep))
    rad=plate=err=np.nan
    if used and ok.sum()>=4 and np.ptp(y[ok])>max(.2,tol/2):
        error=np.mean(np.abs(prof[:,ok]-y[ok]),axis=1);ix=int(error.argmin());rad=float(R[ix]);plate=float(Q[ix]);err=float(error[ix])
    widths=[]
    for d in (1.,2.,4.,8.):
        lab,num=nd.label(depth<=d);q=(lab==lab[h,h]) if lab[h,h] else np.zeros_like(depth,bool);widths.append(float(2*p*np.sqrt(q.sum()/np.pi)))
    lab,_=nd.label(depth<=4.);q=np.argwhere(lab==lab[h,h]);anis=0.
    if len(q)>3:
        ev=np.linalg.eigvalsh(np.cov(q.T));anis=float((ev[-1]-ev[0])/(ev[-1]+ev[0]+1e-8))
    edge=float(np.mean(np.r_[depth[0],depth[-1],depth[:,0],depth[:,-1]]<=4))
    return np.array([rad,plate,sep,cos,sin,dz,r2,err,prom,depth.mean(),np.sqrt(np.mean(depth**2)),np.mean(depth<=max(.2,tol/2)),*widths,anis,edge,count,used,skip,tol,relief,p],dtype='f4')

def enc(x):return np.concatenate([np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.),np.isfinite(x).astype('f4')],axis=-1)
def aggregate(g):
    # Explicit missingness; preserve separate trace/retrace and lateral evidence.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(g,axis=0);lo=np.nanmin(g,axis=0);hi=np.nanmax(g,axis=0)
    return np.r_[enc(med),enc(hi-lo),np.isfinite(g).mean(0)].astype('f4')

def _noise(u,v):
    d=np.diff(u-v,n=2,axis=1);return max(.05,float(3.0*1.4826*np.median(abs(d-np.median(d)))/np.sqrt(12)))

def _edge(U):
    return float(np.mean(np.r_[U[0],U[-1],U[:,0],U[:,-1]]>=-4.))

def _texture(z,p):
    dx=np.diff(z,axis=1)/p;dy=np.diff(z,axis=0)/p
    return np.array([np.quantile(z,.9)-np.quantile(z,.1),np.sqrt(np.mean(dx*dx)),np.sqrt(np.mean(dy*dy)),np.sqrt(np.mean(np.diff(dx,axis=1)**2)),np.sqrt(np.mean(np.diff(dy,axis=0)**2))])

def _dist(a,b):return float(np.mean(abs(np.log((a+.03)/(b+.03)))))

def _forward_check(U,t,r,p,ref,tol):
    """Candidate learned elsewhere; reconstruct trace, predict retrace and vice versa.
    Compare to identity (sharp limit), assess restored texture vs early reference.
    No same-region ground truth; residual cannot prove the true tip.
    """
    h=len(U)//2; n,w=t.shape
    rel=max(float(np.ptp(t)),float(np.ptp(r)),.05);mask=U>=-rel-1e-5
    if _edge(U)>.75 or np.ptp(U)<=tol/2 or mask.sum()>4500:
        return np.full(6,np.nan)
    active=np.argwhere(mask)-h;eff=int(np.max(abs(active))) if active.size else 0
    # Crop only unreachable kernel points. Full two-operation support must fit.
    if eff<h:
        U=U[h-eff:h+eff+1,h-eff:h+eff+1];mask=mask[h-eff:h+eff+1,h-eff:h+eff+1];h=eff
    side=min(n,w,4*h+32)
    if side<=4*h+5:return np.full(6,np.nan)
    y=(n-side)//2;x=(w-side)//2;t=t[y:y+side,x:x+side];r=r[y:y+side,x:x+side];z=(t+r)/2
    def project(a):
        s=nd.grey_erosion(a,footprint=mask,structure=U,mode='constant',cval=np.inf)
        f=nd.grey_dilation(s,footprint=mask,structure=U,mode='constant',cval=-np.inf)
        return s,f
    st,ft=project(t);sr,fr=project(r);s=(st+sr)/2
    # Restrict scoring to an inner area with both contact directions represented.
    border=max(1,2*h)
    sl=np.s_[border:side-border,border:side-border]
    rms=lambda a:float(np.sqrt(np.mean(a[sl]**2)))
    cross=.5*(rms(ft-r)+rms(fr-t));noise=rms(t-r);closure=.5*(rms(ft-t)+rms(fr-r));scale=max(tol,noise,.05)
    # sharp limit S=I has zero self residual; cross residual is trace-retrace disagreement.
    return np.array([cross/scale,closure/scale,(cross-noise)/scale,rms(z-s)/scale,_dist(_texture(z[sl],p),ref)-_dist(_texture(s[sl],p),ref),mask.mean()])

def _long_replica(z,p):
    # High-pass displacement cue, only a proposal for increasing support.
    if min(z.shape)<8:return False
    q=z-nd.gaussian_filter(z,max(1.,3./p));q=q*np.outer(np.hanning(q.shape[0]),np.hanning(q.shape[1]));ac=np.fft.fftshift(np.fft.ifft2(abs(np.fft.fft2(q))**2).real);cy,cx=np.array(q.shape)//2;yy,xx=np.ogrid[-cy:q.shape[0]-cy,-cx:q.shape[1]-cx];d=np.hypot(yy,xx)*p;sel=(d>=24)&(d<=45)
    return bool(sel.any() and ac[cy,cx]>1e-8 and np.max(ac[sel])/ac[cy,cx]>.22)

def extract(t,r,pitch,minpitch=1.,sites=SITES):
    t=np.asarray(t,'f4');r=np.asarray(r,'f4');assert t.shape==r.shape and t.ndim==2 and np.isfinite(t).all() and np.isfinite(r).all()
    n,w=t.shape;stride=max(1,int(np.ceil(minpitch/pitch-1e-9)));px=pitch*stride;hmax=max(1,int(HALF_NM/px));ends=np.unique(np.r_[np.arange(FIRST,n,STEP),n-1]);maps=[];raw=[];A=[];quality=[];ref=None
    for e in ends:
        # Use 128 rows when the last two blocks show a large texture change;
        # otherwise 192 rows improve constraints. No future rows or labels.
        start=max(0,e-WINDOW+1);a=(t[start:e+1:stride,::stride]+r[start:e+1:stride,::stride])/2
        recent=_texture(a[-max(8,64//stride):],px);previous=_texture(a[:max(8,64//stride)],px)
        window=128 if _dist(recent,previous)>.45 else WINDOW
        start=max(0,e-window+1);tt=t[start:e+1:stride,::stride];rr=r[start:e+1:stride,::stride];gg=[];mm=[];ks=[];supports=[];tiles=[];tols=[];changes=[];counts=[]
        for j in range(2):
            u=np.array_split(tt,2,axis=1)[j];v=np.array_split(rr,2,axis=1)[j];tiles.append((u,v));tol=_noise(u,v);tols.append(tol)
            for z in (u,v):
                h=min(hmax,max(1,int(24./px)),(min(z.shape)-3)//2)
                U,used,skip,passes,change=btr(z,h,tol,sites,PASSES,diagnostics=True)
                # If the upper envelope contacts the boundary, test wider support
                # from scratch. A small finite-support fit is NOT a bound for a longer tip.
                hh=min(hmax,(min(z.shape)-3)//2)
                if hh>h and (not used or _edge(U)>.08 or _long_replica(z,px)):
                    U,used,skip,passes,change=btr(z,hh,tol,sites,PASSES,diagnostics=True);h=hh
                g=geometry(U,px,tol,used,skip,float(np.ptp(z)))
                if not used or np.max(-U)<=max(.05,tol/2) or _edge(U)>.75:g[:19]=np.nan
                gg.append(g);ks.append(U);supports.append(h*px);changes.append(change);counts.append(passes)
                pad=np.full((2*hmax+1,2*hmax+1),np.nan,'f4');pad[hmax-h:hmax+h+1,hmax-h:hmax+h+1]=U;mm.append(pad)
        if ref is None:ref=[_texture((u+v)/2,px) for u,v in tiles]
        checks=[]
        for i,U in enumerate(ks):
            j=1-i//2;checks.append(_forward_check(U,*tiles[j],px,ref[j],tols[j]))
        gg=np.stack(gg);checks=np.stack(checks);mm=np.stack(mm)
        # Consensus on common finite support. Exclude estimates with poor boundary
        # constraint, no used sites, or excessive cross-channel projection error.
        valid=(gg[:,17]<.75)&(gg[:,19]>0)&np.isfinite(checks[:,0])&(checks[:,2]<2.)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            if valid.any():
                common=min(len(ks[i])//2 for i in np.flatnonzero(valid));stack=np.stack([ks[i][len(ks[i])//2-common:len(ks[i])//2+common+1,len(ks[i])//2-common:len(ks[i])//2+common+1] for i in np.flatnonzero(valid)])
                consensus=np.median(stack,axis=0);cg=geometry(consensus,px,float(np.median(tols)),int(gg[valid,19].sum()),float(np.mean(gg[valid,20])),float(np.median(gg[valid,22])));dis=float(np.mean(np.std(stack,axis=0)))
            else:cg=np.full(len(RAW_NAMES),np.nan);dis=np.nan
        # Parametric regularisation of each lateral-region envelope; verification
        # always on the opposite lateral region, never on the fit region.
        param=[];sensitivity=[]
        for j in range(2):
            ii=[i for i in (2*j,2*j+1) if gg[i,19]>0 and np.ptp(ks[i])>max(.05,tols[j]/2)]
            records=np.full((4,13),np.nan,dtype='f4')
            if ii:
                # More constrained native envelope supplies proposal. No class or
                # ground truth selects the tile. Retain both tile measurements in X.
                i=max(ii,key=lambda i:float(np.mean(np.minimum(-ks[i],12.))))
                g0=geometry(ks[i],px,tols[j],int(gg[i,19]),gg[i,20],gg[i,22])
                # Multi-threshold sensitivity on the SAME observed channel,
                # separate from trace/retrace discrepancy. Reduced landmark budget
                # is deliberate for throughput, hence this is an approximate sensitivity.
                u0=ks[i];h0=len(u0)//2;z0=tiles[j][i%2];t0=max(.05,tols[j]*1.33)
                u1,k1,_=btr(z0,h0,t0,max(4,sites//2),2)
                if k1:
                    sensitivity.append([float(np.sqrt(np.mean((np.maximum(u1,-12)-np.maximum(u0,-12))**2))),_edge(u1),float(k1),t0])
                else:sensitivity.append([np.nan,np.nan,0,t0])
                for kind,K,loss,params in fit_candidates(ks[i],px,tols[j],g0,float(gg[i,22])):
                    k=['healthy','blunt','fracture','double'].index(kind)
                    fwd=_forward_check(K,*tiles[1-j],px,ref[1-j],tols[1-j]);records[k,0]=loss;records[k,1:1+len(params)]=params;records[k,7:]=fwd
            else:sensitivity.append([np.nan,np.nan,0,np.nan])
            param.append(records)
        param=np.stack(param)
        reliability=float(valid.mean()) # fraction of independently verified envelopes
        ex=np.r_[enc(checks).ravel(),enc(cg),enc(param).ravel(),enc(np.asarray(sensitivity)).ravel(),supports,counts,changes,enc(np.array([dis])),window,reliability].astype('f4');A.append(np.r_[aggregate(gg),ex]);maps.append(mm);raw.append(gg);quality.append(reliability)
    A=np.stack(A);diff=np.vstack([np.zeros_like(A[:1]),np.diff(A,axis=0)]);X=np.column_stack([A,A-A[:1],diff]).astype('f4')
    return X,ends,np.stack(raw),np.stack(maps),px

def selftest():
    # Known isolated sharp spike: its image is the actual tip kernel.
    h=8;yy,xx=np.ogrid[-h:h+1,-h:h+1];T=-(xx*xx+yy*yy)/8.;T=T.astype('f4');S=np.zeros((100,100),'f4');S[50,50]=100.;I=nd.grey_dilation(S,structure=T,mode='constant',cval=-np.inf);U,k,_=btr(I,h,0.,12,2);assert k>0 and np.max(abs(U-T))<1e-4,(k,np.max(abs(U-T)))
    # Asymmetric, recessed double tip, exact noiseless single spike.
    T=np.maximum(T,-1.-((xx-4)**2+(yy+2)**2)/5).astype('f4');I=nd.grey_dilation(S,structure=T,mode='constant',cval=-np.inf);U,k,_=btr(I,h,0.,12,2);assert np.max(abs(U-T))<1e-4,np.max(abs(U-T))
    # Multiple unknown sample objects: true kernel must remain within upper bound.
    rng=np.random.default_rng(6);S=nd.gaussian_filter(rng.random((100,100)).astype('f4')*20,1);I=nd.grey_dilation(S,structure=T,mode='constant',cval=-np.inf);U,_,_=btr(I,h,0.,12,2);assert np.min(U-T)>-1e-4,np.min(U-T)
    U,k,_=btr(np.zeros((100,100),'f4'),h,.05);assert k==0 and np.all(U==0)
    # A later change must not alter a previously available envelope or feature.
    t=rng.normal(size=(256,128)).astype('f4');r=t.copy();x,e,g,m,_=extract(t,r,5.,2.,6);t[192:]+=100;x2,e2,g2,m2,_=extract(t,r,5.,2.,6);assert np.array_equal(x[e<192],x2[e2<192]) and np.array_equal(m[e<192],m2[e2<192],equal_nan=True)
    print('Compiled contact updates:',COMPILED,flush=True);print('Self-test passed: exact sharp-spike and asymmetric two-apex recovery; upper-bound constraint on unknown surface; flat handling; causal prefix.',flush=True)

def work(task):
    row,dest,minpitch,sites=task
    if not dest.exists():
        import afm_line_detector as line
        with threadpool_limits(limits=1):
            line.init(ENG,D);t,r,p=line.READER.read_maps({k:v for k,v in row.items() if not pd.isna(v)});assert t.shape==(1024,1024) and r.shape==t.shape
            X,E,G,M,px=extract(t,r,float(p),minpitch,sites);tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,X=X,E=E,G=G,M=M,pitch=px,native_pitch=p);tmp.replace(dest)
    with np.load(dest,allow_pickle=False) as z:return z['X'],z['E'],z['G']

def read(z,n):
    with zipfile.ZipFile(z) as f,f.open(n) as g:return pd.read_csv(g,compression='gzip' if n.endswith('.gz') else None)
def summary(X):return np.column_stack([X[:,0],X[:,-1],np.mean(X[:,-3:],axis=1),np.quantile(X,.1,axis=1),np.quantile(X,.9,axis=1)])
def model(jobs):return ExtraTreesClassifier(n_estimators=96,min_samples_leaf=4,max_features=.5,class_weight='balanced',random_state=61,n_jobs=jobs)
def proba(m,x):
    a=np.zeros((len(x),5));a[:,m.classes_.astype(int)]=m.predict_proba(x);return a

def local_weights(y,scan):
    y=np.asarray(y,int);keys=np.asarray(scan,int)*5+y;cnt=np.bincount(keys);w=1./cnt[keys];tot=np.bincount(y,weights=w,minlength=5);w/=np.maximum(tot[y],1e-9);return w/w.mean()

def seq_features(w):
    # Local class trajectory: persistent suffix evidence and change point.
    # Uses local-state predictions only, never true onset or true geometry.
    w=np.clip(w,1e-6,1.);n,k,_=w.shape;od=np.log(w[:,:,1:])-np.log(w[:,:,:1]);su=np.cumsum(od[:,::-1],axis=1)[:,::-1]/np.sqrt(np.arange(k,0,-1)[None,:,None]);cp=su.argmax(1)/max(1,k-1)
    v=[w.mean(1),w.max(1),w[:,-3:].mean(1),w[:,:3].mean(1),su.max(1),cp]
    for width in (2,4,8):
        j=min(k,width);c=np.concatenate([np.zeros((n,1,5)),w.cumsum(1)],axis=1);av=(c[:,j:]-c[:,:-j])/j;v += [av.max(1),av[:,-1]]
    return np.column_stack(v)

def fit(X,E,Y,y,truth,ids,jobs,groups=None):
    A=X[ids].reshape(-1,X.shape[-1]);Y0=Y[ids].ravel();n,k=X[ids].shape[:2];weights=local_weights(Y0,np.repeat(np.arange(n),k))
    heads=[model(jobs).fit(summary(X[ids]),y[ids]),model(jobs).fit(A,Y0,sample_weight=weights)];reg={}
    for j,cl in CONDITIONS.items():
        valid=np.isin(Y0,cl);T=truth[ids,:,j].ravel();valid&=np.isfinite(T)
        if valid.sum()>=5:reg[j]=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,max_features=.7,n_jobs=jobs,random_state=61).fit(A[valid],T[valid])
    # Within outer training scans, local-state predictions for the scan head
    # are cross-fitted by group; no in-sample local predictions train the head.
    gr=np.asarray(groups)[ids] if groups is not None else np.asarray(ids);oof=np.zeros((n,k,5));folds=StratifiedGroupKFold(3,shuffle=True,random_state=173)
    for tr,te in folds.split(np.zeros(n),y[ids],gr):
        yy=Y[ids[tr]].ravel();ww=local_weights(yy,np.repeat(np.arange(len(tr)),k));lm=model(jobs).fit(X[ids[tr]].reshape(-1,X.shape[-1]),yy,sample_weight=ww)
        oof[te]=proba(lm,X[ids[te]].reshape(-1,X.shape[-1])).reshape(len(te),k,5)
    temporal=make_pipeline(StandardScaler(),LogisticRegression(C=.12,max_iter=500,class_weight='balanced')).fit(seq_features(oof),y[ids]);heads.append(temporal)
    return heads,reg

def predict(m,X,E):
    heads,reg=m;A=X.reshape(-1,X.shape[-1]);q0=proba(heads[0],summary(X));w=proba(heads[1],A).reshape(len(X),X.shape[1],5);q=.5*q0+.5*proba(heads[2],seq_features(w));prob=np.zeros((len(X),1024));g=np.full((len(X),X.shape[1],9),np.nan)
    for i,(e,p) in enumerate(zip(E,w)):
        ix=np.searchsorted(e,np.arange(1024),side='right')-1;ok=ix>=0;prob[i,ok]=1-p[ix[ok],0]
    for j,r in reg.items():g[:,:,j]=r.predict(A).reshape(X.shape[:2])
    return q,prob,g

def raw_median(GG):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return np.nanmedian(GG,axis=2)

def geom_metrics(out,tag,d,E,GG,pred,truth,old,Y):
    # Baseline and new MAE on the exact same acquired window-end rows.
    # Direct raw reconstruction reports coverage and MAE on identified subset;
    # calibrated estimates and previous model report complete eligible samples.
    direct=raw_median(GG);mapping={0:0,1:1,3:2,4:3,5:4,6:5,7:6};rows=[];m=[]
    for i,sid in enumerate(d.scan_id):
        for j,e in enumerate(E[i]):
            z=dict(scan_id=sid,line=int(e),true_class=int(Y[i,j]),effective_pitch_nm=float(GG[i,j,0,-1]),valid_tile_count=int(np.isfinite(GG[i,j,:,9]).sum()))
            for k,n in G.items():z.update({f'true_{k}':truth[i,j,k],f'previous_{k}':old[i,j,k],f'calibrated_{k}':pred[i,j,k],f'direct_{k}':direct[i,j,mapping[k]]})
            rows.append(z)
    df=pd.DataFrame(rows);df.to_csv(out/f'{tag}_geometry.csv.gz',index=False,compression='gzip')
    tile=pd.DataFrame(GG.reshape(-1,len(RAW_NAMES)),columns=RAW_NAMES);tile.insert(0,'tile_channel',np.tile(['left_trace','left_retrace','right_trace','right_retrace'],E.size));tile.insert(0,'line',np.repeat(E.ravel(),4));tile.insert(0,'scan_id',np.repeat(d.scan_id.to_numpy(),E.shape[1]*4));tile.to_csv(out/f'{tag}_tile_geometry.csv.gz',index=False,compression='gzip')
    for k,cl in CONDITIONS.items():
        if k==5:continue
        sel=np.isin(Y,cl);a=truth[:,:,k][sel]
        for name,arr in [('previous',old),('direct',direct),('calibrated',pred),('blend25',.75*old+.25*pred)]:
            b=arr[:,:,mapping[k] if name=='direct' else k][sel]
            if k==4:
                a=np.arctan2(truth[:,:,5][sel],truth[:,:,4][sel]);bb=arr[:,:,mapping[5] if name=='direct' else 5][sel];norm=np.hypot(b,bb);b=np.arctan2(bb,b);b[norm<1e-8]=np.nan;err=np.abs(np.angle(np.exp(1j*(a-b))))*90/np.pi;param='axis_angle_deg_mod180'
            else:err=abs(a-b);param=G[k]
            ok=np.isfinite(err);m.append(dict(split=tag,parameter=param,model=name,n_eligible=len(err),n_estimated=int(ok.sum()),coverage=float(ok.mean()) if len(ok) else 0,mae=float(err[ok].mean()) if ok.any() else np.nan))
    return m

def target_arrays(z,name,d,E):
    df=read(z,name).set_index(['scan_id','line']);ix=pd.MultiIndex.from_arrays([np.repeat(d.scan_id.to_numpy(),E.shape[1]),E.ravel()]);q=df.loc[ix];assert len(q)==E.size
    true=q[[f'true_{k}' for k in range(9)]].to_numpy().reshape(*E.shape,9);old=q[[f'pred_{k}' for k in range(9)]].to_numpy().reshape(*E.shape,9);Y=q.true_class.to_numpy(int).reshape(E.shape);return true,old,Y

def score_class(y,p):
    cm=confusion_matrix(y,p,labels=np.arange(5));return dict(accuracy=float((y==p).mean()),binary_accuracy=float(((y>0)==(p>0)).mean()),macro_f1=float(f1_score(y,p,average='macro')),**{f'recall_{i}':float(cm[i,i]/max(1,cm[i].sum())) for i in range(5)})

def temporal_fusion(path,out,tr,val,fold,Q,VQ,X,VX):
    # Existing temporal probability columns describe the development-selected
    # temporal arm. Its own selection has used all development labels; this
    # secondary cross-fit is therefore exploratory, not fully nested end-to-end.
    def load(tag,d):
        q=read(path,tag+'_predictions.csv').set_index('scan_id').loc[d.scan_id];assert np.array_equal(q.true,d.label)
        a=q[COLS].to_numpy(float);assert np.isfinite(a).all() and np.allclose(a.sum(1),1,atol=1e-5);return a
    B=load('development',tr);VB=load('official_val',val);y=tr.label.to_numpy(int);vy=val.label.to_numpy(int)
    def quality(x):
        # Raw quality feature is the final element of the first third of X.
        q=x[:,:,x.shape[-1]//3-1];return np.clip(np.mean(q[:,-5:],axis=1),0,1)
    q,vq=quality(X),quality(VX)
    # Fixed small grid. Quality gate attenuates contribution where the tip
    # envelope failed verification. No validation-driven choice.
    opts=[(0.,False)]+[(w,g) for w in (.05,.10,.20,.30) for g in (False,True)]
    def mix(b,p,r,opt):
        w,g=opt;v=w*r if g else np.full(len(b),w);return (1-v[:,None])*b+v[:,None]*p
    def choose(ix):
        return max(opts,key=lambda opt:(np.mean(mix(B,Q,q,opt)[ix].argmax(1)==y[ix]),-opt[0],opt[1]))
    cross=np.zeros_like(B);choices=[]
    for f in sorted(set(fold)):
        opt=choose(fold!=f);choices.append(opt);cross[fold==f]=mix(B,Q,q,opt)[fold==f]
    winner=choose(np.ones(len(y),bool));rows=[]
    for tag,d,b,p,r,labels in [('development',tr,B,Q,q,y),('official_val',val,VB,VQ,vq,vy)]:
        arms={f'w{w:.2f}_quality{int(g)}':mix(b,p,r,(w,g)) for w,g in opts};arms['selected']=mix(b,p,r,winner)
        if tag=='development':arms['secondary_crossfit']=cross
        frame=pd.DataFrame(dict(scan_id=d.scan_id,true=labels,verification_fraction=r))
        for name,a in arms.items():rows.append(dict(split=tag,model=name,**score_class(labels,a.argmax(1))));frame[name]=a.argmax(1)
        for i in range(5):frame[f'p{i}']=arms['selected'][:,i]
        frame.to_csv(out/f'{tag}_temporal_fusion.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'temporal_fusion_metrics.csv',index=False);(out/'temporal_fusion_selection.json').write_text(json.dumps(dict(winner=winner,fold_choices=choices,note='Development-selected temporal archive; secondary crossfit not fully nested end-to-end; labelled validation previously inspected; full-image classification only.'),indent=2));print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--jobs',type=int,default=4);ap.add_argument('--min-pitch',type=float,default=1.);ap.add_argument('--sites',type=int,default=SITES);ap.add_argument('--temporal-results',type=Path);ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-only',action='store_true');args=ap.parse_args();assert args.jobs>0 and 1<=args.min_pitch<=5 and args.sites>=4
    selftest()
    if args.self_test:return
    import afm_line_detector as line
    v=L/'V7_350';d=pd.read_csv(v/'selected_scans.csv',dtype={'scan_id':str,'group':str});d=d[d.dataset=='project'].sort_values('scan_id').reset_index(drop=True);tr=d[d.split=='train'].reset_index(drop=True);val=d[d.split=='val'].reset_index(drop=True);assert len(tr)==150 and len(val)==50 and d.scan_id.is_unique
    for col in ('trace','retrace'):
        assert all(Path(p).is_file() for p in d[col]),'Run python run_inverse_windows.py --check-only first'
    zm=L/'AFM_Physics_Noise_50'/'Physics_Noise_Results.zip';zc=L/'AFM_Physics_Combined'/'Combined_Results.zip';zv=L/'AFM_Final_Validation'/'Final_Validation_Results.zip';zr=L/'AFM_Ranked_Correspondence'/'Ranked_Correspondence_Results.zip'
    b=read(zm,'predictions.csv');b=b[b.arm=='legacy_geometry_plus_new'].set_index('scan_id').loc[tr.scan_id];fold=b.fold.to_numpy(int);assert np.array_equal(b.true,tr.label)
    for f in set(fold):assert not (set(tr.group[fold==f])&set(tr.group[fold!=f])),'Group leakage'
    # Verify all archive inputs, exact line grid, and representative image read.
    E0=np.tile(np.arange(FIRST,1024,STEP),(len(tr),1));E0=np.column_stack([E0,np.full(len(tr),1023)]) if E0[0,-1]!=1023 else E0
    T0,O0,Y0=target_arrays(zc,'C_challenge_dev_geometry.csv.gz',tr,E0);target_arrays(zv,'C_official_val_geometry.csv.gz',val,np.tile(E0[0],(len(val),1)))
    line.init(ENG,D);t,r,p=line.READER.read_maps(tr.iloc[0].dropna().to_dict());assert t.shape==r.shape==(1024,1024)
    print('Preflight passed: 150 development + 50 labelled validation; archived geometry truth and image paths verified.',flush=True)
    if args.check_only:return
    out=L/'AFM_Blind_Tip_V3';out.mkdir(exist_ok=True);sig=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name("btr_v3_core.py").read_bytes()+str((args.min_pitch,args.sites)).encode()).hexdigest()[:12];cache=out/('cache_'+sig);cache.mkdir(exist_ok=True)
    def process(d,tag):
        rows=[];tasks=[(q,cache/(q['scan_id']+'.npz'),args.min_pitch,args.sites) for q in d.to_dict('records')];start=time.monotonic()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i,z in enumerate(pool.map(work,tasks),1):rows.append(z);print(f'{tag} {i}/{len(tasks)} ({time.monotonic()-start:.1f}s)',flush=True)
        return [np.stack(q) for q in zip(*rows)]
    X,E,GG=process(tr,'Development BTR');assert np.array_equal(E,E0);T,O,Y=T0,O0,Y0;y=tr.label.to_numpy(int);Q=np.zeros((len(y),5));A=np.zeros((len(y),1024));Gpred=np.full(T.shape,np.nan)
    for f in sorted(set(fold)):
        te=fold==f;m=fit(X,E,Y,y,T,np.flatnonzero(~te),args.jobs,tr.group.to_numpy());Q[te],A[te],Gpred[te]=predict(m,X[te],E[te]);print('OOF fold',f,flush=True)
    m=fit(X,E,Y,y,T,np.arange(len(y)),args.jobs,tr.group.to_numpy());joblib.dump(m,out/'btr_v3_calibration_models.joblib',compress=3)
    VX,VE,VGG=process(val,'Validation BTR');VQ,VA,VG= predict(m,VX,VE);VT,VO,VY=target_arrays(zv,'C_official_val_geometry.csv.gz',val,VE)
    geom=geom_metrics(out,'development',tr,E,GG,Gpred,T,O,Y)+geom_metrics(out,'official_val',val,VE,VGG,VG,VT,VO,VY);pd.DataFrame(geom).to_csv(out/'geometry_metrics.csv',index=False)
    cls=[];causal=[];rules={};fixed_rule=(.15,.8,1)
    for tag,df,q,a,z,stem in [('development',tr,Q,A,zc,'C_challenge_dev'),('official_val',val,VQ,VA,zv,'C_official_val')]:
        y=df.label.to_numpy(int);on=df.onset.to_numpy(int);c=read(z,stem+'_predictions.csv');C=c[c.branch=='physics'].set_index('scan_id').loc[df.scan_id];assert np.array_equal(C.true,y);C=C[COLS].to_numpy();p=read(zr,tag+'_line_probabilities.csv.gz');prev=p.pivot(index='scan_id',columns='line',values='previous_fusion').loc[df.scan_id].to_numpy();oldres=read(zr,tag+'_C2000_predictions.csv').set_index('scan_id').loc[df.scan_id].healthy_rescue.to_numpy(int)
        preds={'C2000':C.argmax(1),'previous_healthy_rescue':oldres,'BTR_only':q.argmax(1),'BTR_blend15':(.85*C+.15*q).argmax(1),'BTR_blend25':(.75*C+.25*q).argmax(1)}
        for name,pr in preds.items():cls.append(dict(split=tag,model=name,**score_class(y,pr)));pd.DataFrame(confusion_matrix(y,pr,labels=range(5))).to_csv(out/f'{tag}_{name}_confusion.csv',index=False)
        pd.DataFrame(dict(scan_id=df.scan_id,true=y,verification_fraction=np.mean((X if tag=='development' else VX)[:,-5:,(X if tag=='development' else VX).shape[-1]//3-1],axis=1),**preds,**{f'btr_p{i}':q[:,i] for i in range(5)})).to_csv(out/f'{tag}_predictions.csv',index=False)
        # BTR unavailable until first complete window: preserve prior probability before that line.
        fused=a.copy();fused[:,:FIRST]=prev[:,:FIRST];streams={'previous_fusion':prev,'BTR_only':a,'BTR_blend10':.9*prev+.1*fused,'BTR_blend25':.75*prev+.25*fused}
        truth=(y[:,None]>0)&(np.arange(1024)[None,:]>=on[:,None]);alarms={}
        for name,prob in streams.items():
            # Use the same predeclared alarm rule for all arms. No threshold tuning on validation.
            alarm=line.alarm(prob,fixed_rule);alarms[name]=alarm;causal.append(dict(split=tag,model=name,auc=float(roc_auc_score(truth.ravel(),prob.ravel())),**line.stats(y,on,alarm)))
        pd.DataFrame(dict(scan_id=df.scan_id,onset=on,true=y,**alarms)).to_csv(out/f'{tag}_alarms.csv',index=False)
        pd.DataFrame(dict(scan_id=np.repeat(df.scan_id.to_numpy(),1024),line=np.tile(np.arange(1024),len(df)),btr_available=np.tile(np.arange(1024)>=FIRST,len(df)),**{k:v.ravel() for k,v in streams.items()})).to_csv(out/f'{tag}_line_probabilities.csv.gz',index=False,compression='gzip')
        # Export full progressive envelope maps for one representative of each class
        # plus historical hard case. Selection only for display after predictions.
        for sid in set(df.groupby('label').first().scan_id)|({'scan_train_089'}&set(df.scan_id)):
            with np.load(cache/(sid+'.npz'),allow_pickle=False) as z:np.savez_compressed(out/f'inspect_{sid}.npz',M=z['M'],E=z['E'],G=z['G'],pitch=z['pitch'],native_pitch=z['native_pitch'],raw_names=np.array(RAW_NAMES))
    if args.temporal_results:
        temporal_fusion(args.temporal_results,out,tr,val,fold,Q,VQ,X,VX)
    pd.DataFrame(cls).to_csv(out/'classification.csv',index=False);pd.DataFrame(causal).to_csv(out/'causal.csv',index=False);print(pd.DataFrame(cls).to_string(index=False));print(pd.DataFrame(geom).to_string(index=False));print(pd.DataFrame(causal).to_string(index=False))
    (out/'protocol.json').write_text(json.dumps(dict(window=WINDOW,step=STEP,first=FIRST,half_support_nm=HALF_NM,min_pitch=args.min_pitch,sites=args.sites,passes=PASSES,max_contacts="all feasible; exact early exit",raw_names=RAW_NAMES,alarm_rule=fixed_rule,protocol='Native-resolution all-feasible-contact BTR with compiled early exits; constrained parametric fits and cross-region verification; noise tolerance heuristic; rolling windows may mix tip states; no unique reconstruction. Independent left/right trace/retrace bounds. No truth at extraction. Development group OOF, frozen full development calibration, previously inspected labelled validation. Baseline geometry scored on identical window-end rows; direct MAE conditional on estimated values, coverage reported. Experimental provenance has not been stratified in this run; no blind-test data.'),indent=2))
    with zipfile.ZipFile(out/'Blind_Tip_V3_Results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.suffix in ('.csv','.json','.gz') or f.name.startswith('inspect_') and f.suffix=='.npz':z.write(f,f.name)
    print('Saved',out/'Blind_Tip_V3_Results.zip',flush=True)
if __name__=='__main__':main()
