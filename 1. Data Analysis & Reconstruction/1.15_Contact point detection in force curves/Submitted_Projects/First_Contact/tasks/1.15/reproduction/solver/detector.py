#!/usr/bin/env python3
"""Per-candidate, three-family physical curve fits and named baselines."""
from pathlib import Path
import json, sys, importlib.util
import numpy as np

ROOT=Path(__file__).resolve().parent
TYPES=('no_adhesion','jump_to_contact','gradual_viscous')
TURN=75
CANDIDATES=np.arange(8,67,dtype=float)
def _profile(c,kind,turn=TURN):
    t=np.arange(turn+1,dtype=float)
    delay=6.0 if kind!='gradual_viscous' else 9.0
    st=min(c+delay,turn-1.0)
    u=np.clip((t-st)/(turn-st),0,1)
    power={'no_adhesion':1.2,'jump_to_contact':1.0,'gradual_viscous':.85}[kind]
    z=u**power
    if kind=='jump_to_contact':
        z-=.19*np.exp(-.5*((t-(c-2))/3.5)**2)
    elif kind=='gradual_viscous':
        z-=.16*np.exp(-.5*((t-(c-3))/5.0)**2)
    return z

def _sigma(y):
    b=y[:,:12]
    d=np.diff(b,axis=1)
    med=np.median(d,axis=1,keepdims=True)
    return np.maximum(1.4826*np.median(np.abs(d-med),axis=1)/np.sqrt(2),.12)

def predict(curves,temperature=1.0,interval_scale=1.0,turn=TURN):
    y=np.asarray(curves,float); y=np.atleast_2d(y)
    assert y.shape[1]==150
    if not 60<=turn<=90: raise ValueError('turn must be between samples 60 and 90')
    candidates=np.arange(8,turn-8,dtype=float); tvec=np.arange(turn+1,dtype=float)
    a=y[:,:turn+1];n=len(y); sigma=_sigma(y)
    tc=tvec-tvec.mean(); a0=np.ones(len(tvec))
    sse=np.empty((n,len(TYPES),len(candidates)))
    for k in range(len(TYPES)):
        for j,c in enumerate(candidates):
            z=_profile(c,TYPES[k],turn)
            # Fit a free offset, slow linear drift and nonnegative interaction scale.
            # The 3-column least-squares system is cheap and identical for all curves.
            X=np.column_stack([a0,tc,z]); inv=np.linalg.pinv(X.T@X)
            beta=(a@X)@inv
            negative=beta[:,2]<0
            if negative.any():
                Xb=np.column_stack([a0,tc]); ib=np.linalg.pinv(Xb.T@Xb)
                bb=(a[negative]@Xb)@ib
                pred=bb@Xb.T
                err=((a[negative]-pred)**2).sum(1)
                fitted=(a@X.T@beta[j if False else slice(None)]) if False else None
                # Replace only the rows whose physical amplitude would be negative.
                beta[negative,2]=0
            fit=beta@X.T
            err=((a-fit)**2).sum(1)
            if negative.any():
                Xb=np.column_stack([a0,tc]); ib=np.linalg.pinv(Xb.T@Xb)
                bb=(a[negative]@Xb)@ib
                err[negative]=((a[negative]-bb@Xb.T)**2).sum(1)
            sse[:,k,j]=err
    # Likelihood temperature is selected on development simulations only.
    logp=-sse/(2*np.maximum(sigma[:,None,None]**2,1e-4)*temperature)
    logp-=np.max(logp,axis=(1,2),keepdims=True)
    p=np.exp(np.clip(logp,-700,0)); p/=p.sum((1,2),keepdims=True)
    pc=p.sum(1)
    pos=np.empty(n);lo=np.empty(n);hi=np.empty(n);tprob=np.empty((n,3))
    for i in range(n):
        cdf=np.cumsum(pc[i]); pos[i]=np.interp(.5,cdf,candidates)
        qlo=np.interp(.05,cdf,candidates);qhi=np.interp(.95,cdf,candidates)
        lo[i]=pos[i]+interval_scale*(qlo-pos[i]);hi[i]=pos[i]+interval_scale*(qhi-pos[i])
        tprob[i]=p[i].sum(1)
    return {'position':pos,'lo90':lo,'hi90':hi,'contact_probability':pc,
            'type_probability':tprob,'type_names':np.array(TYPES),'candidate_samples':candidates.copy(),
            'sigma':sigma,'sse':sse}

def baselines(curves,turn=TURN):
    y=np.atleast_2d(np.asarray(curves,float)); a=y[:,:turn+1];n=len(y)
    threshold=np.empty(n);two=np.empty(n);vr=np.empty(n)
    ix=np.arange(turn+1)
    for i in range(n):
        b=np.median(a[i,:12]); d=np.diff(a[i,:12]); sig=max(1.4826*np.median(np.abs(d-np.median(d)))/np.sqrt(2),.12)
        hit=np.flatnonzero(a[i]>b+3*sig); threshold[i]=hit[0] if len(hit) else turn
        best=(np.inf,turn)
        for c in range(8,turn-8):
            x1=ix[:c];x2=ix[c:]
            if len(x1)<3 or len(x2)<3:continue
            p1=np.polyfit(x1,a[i,:c],1);p2=np.polyfit(x2,a[i,c:],1)
            e=((a[i,:c]-np.polyval(p1,x1))**2).sum()+((a[i,c:]-np.polyval(p2,x2))**2).sum()
            if e<best[0]:best=(e,c)
        two[i]=best[1]
        best_ratio=-np.inf;best_c=TURN
        for c in range(12,turn-10):
            before=a[i,max(0,c-12):c];after=a[i,c:min(turn+1,c+12)]
            if len(before)<6 or len(after)<6:continue
            # Correct orientation: a variance rise after candidate gives ratio > 1.
            ratio=np.var(after,ddof=1)/(np.var(before,ddof=1)+1e-4)
            if ratio>best_ratio:best_ratio=ratio;best_c=c
        vr[i]=best_c
    return {'3sigma':threshold,'two_line':two,'variance_ratio':vr}

_OLD=None
def old_learned(curves,turn=TURN):
    global _OLD
    y=np.atleast_2d(np.asarray(curves,float))
    if _OLD is None:
        sys.dont_write_bytecode=True
        path=ROOT/"contact.py"
        spec=importlib.util.spec_from_file_location('old_swarm115_contact_readonly',path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);_OLD=mod
    try:
        return _OLD.detect(y,P=6.0,turn=turn,side='approach')['position']
    except Exception:
        return np.full(len(y),np.nan)

