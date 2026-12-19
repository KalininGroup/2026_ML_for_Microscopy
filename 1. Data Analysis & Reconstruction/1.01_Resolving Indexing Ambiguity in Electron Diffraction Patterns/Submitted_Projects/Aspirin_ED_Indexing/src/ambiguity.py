"""Resolve (h,k,l) vs (l,-k,h) between frames from intensities only.
Information used: cell metric (fixes the operator and Laue 2/m of the lattice), Friedel's law, measured intensities.
For two settings the problem is one sign per frame. Each frame f gives a sparse vector d_f over swap pairs,
d_f[pair] = y(hkl) - y(lkh). Frames in the same setting have positively correlated d_f, frames in opposite
settings negatively. The signs are the leading singular vector of D, then refined with leave-one-out references."""
import numpy as np, scipy.sparse as sp
from cell import *
def normalise(frames,nsh=12,gmin=.08,gmax=1.02):
    """frame scale + common resolution fall-off -> y = compressed normalised amplitude, about zero mean"""
    g=np.concatenate([f['g'] for f in frames]); I=np.concatenate([f['I'] for f in frames]); fid=np.concatenate([np.full(len(f['g']),i) for i,f in enumerate(frames)])
    ed=np.quantile(g,np.linspace(0,1,nsh+1)); sh=np.clip(np.searchsorted(ed,g)-1,0,nsh-1); cen=np.array([g[sh==k].mean() for k in range(nsh)])
    S=np.ones(len(frames)); P=np.maximum(I,0)
    for _ in range(12):
        W=np.array([np.mean(np.minimum((P/S[fid])[sh==k],np.quantile((P/S[fid])[sh==k],.98))) for k in range(nsh)]); W=np.maximum(W,1e-6)
        ex=np.interp(g,cen,W); r=np.minimum(P/ex,0*P+8*S[fid]); S=np.bincount(fid,r,len(frames))/np.maximum(np.bincount(fid,minlength=len(frames)),1); S=np.maximum(S,1e-6); S/=np.median(S)
    e2=P/ex/S[fid]; y=np.sqrt(np.minimum(e2,9)); ms=np.array([y[sh==k].mean() for k in range(nsh)]); y=y-np.interp(g,cen,ms)
    out=[]
    for i,f in enumerate(frames):
        k=fid==i; f['y']=y[k]; f['e2']=e2[k]; f['scale']=S[i]
    return frames
def pair_matrix(frames):
    """rows = frames, columns = swap pairs, entries = signed normalised amplitudes"""
    key={}; r,c,v=[],[],[]
    for i,f in enumerate(frames):
        A=canon(f['H']); B=canon(f['H']@SWAP.T)
        for a,b,y in zip(map(tuple,A),map(tuple,B),f['y']):
            if a==b: continue
            s=1 if a>b else -1; j=key.setdefault(max(a,b),len(key)); r.append(i); c.append(j); v.append(s*y)
    return sp.csr_matrix((v,(r,c)),shape=(len(frames),len(key)))
def solve(frames,nstart=30,seed=0,iters=200):
    """returns signs (+1 keep, -1 swap), confidence z, info. Global sign is arbitrary here."""
    D=pair_matrix(frames); n=D.shape[0]; Wt=D.copy(); Wt.data=Wt.data**2; rng=np.random.default_rng(seed)
    G=(D@D.T).toarray(); np.fill_diagonal(G,0); V=(Wt@Wt.T).toarray(); np.fill_diagonal(V,0); Z=G/np.sqrt(V+np.median(V[V>0]) )
    def polish(s):
        for _ in range(iters):
            c=(G@s)/np.sqrt(V.sum(1)+1e-9); t=np.where(c>=0,1,-1); ch=np.flatnonzero(t!=s)
            if len(ch)==0: break
            ch=ch[rng.random(len(ch))<.5] if len(ch)>1 else ch; s=s.copy(); s[ch]=t[ch]
        return s,float(s@G@s)/2
    ev=np.linalg.eigh(Z)[1][:,-1]; best=polish(np.where(ev>=0,1,-1)); runs=[best]
    for _ in range(nstart): runs.append(polish(rng.choice([-1,1],n)))
    sb,ob=max(runs,key=lambda t:t[1]); agree=[max(np.mean(t[0]==sb),np.mean(t[0]==-sb)) for t in runs if t[1]>.98*ob]
    c=sb*(G@sb)/np.sqrt(V.sum(1)+1e-9)          # leave-one-out z (diagonal removed)
    null=[]
    for _ in range(20):                          # null objective: random sign per observation
        E=D.copy(); E.data=E.data*rng.choice([-1,1],len(E.data)); GG=(E@E.T).toarray(); np.fill_diagonal(GG,0)
        e=np.linalg.eigh(GG/np.sqrt(V+np.median(V[V>0])))[1][:,-1]; s=np.where(e>=0,1,-1)
        for _ in range(60):
            t=np.where(GG@s>=0,1,-1); ch=np.flatnonzero(t!=s)
            if len(ch)==0: break
            s[ch[rng.random(len(ch))<.5]]*=-1
        null.append(float(s@GG@s)/2)
    return sb,c,dict(objective=ob,null_mean=np.mean(null),null_sd=np.std(null),starts_at_best=len(agree),n_starts=len(runs),agree=float(np.min(agree)))
