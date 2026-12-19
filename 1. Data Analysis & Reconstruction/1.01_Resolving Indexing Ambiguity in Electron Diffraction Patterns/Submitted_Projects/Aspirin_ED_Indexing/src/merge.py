"""Reindex, scale, merge in Laue 2/m (lattice point group of the monoclinic metric), write HKLF4 + CSV, compute CC1/2."""
import numpy as np, pandas as pd
from cell import *
def apply(frames,signs):
    out=[]
    for f,s in zip(frames,signs):
        H=f['H'] if s>0 else f['H']@SWAP.T; out.append(dict(H=H,I=f['I']/f['scale'],sig=f['sig']/f['scale'],g=f['g'],file=f['file'],x=f['x']))
    return out
def table(fr,asu=canon):
    H=np.concatenate([f['H'] for f in fr]); return pd.DataFrame(dict(fid=np.concatenate([np.full(len(f['H']),i) for i,f in enumerate(fr)]),
        h=H[:,0],k=H[:,1],l=H[:,2],I=np.concatenate([f['I'] for f in fr]),sig=np.concatenate([f['sig'] for f in fr]),g=np.concatenate([f['g'] for f in fr]))).assign(**dict(zip('HKL',asu(H).T)))
def merged(T):
    m=T.groupby(['H','K','L']).agg(I=('I','mean'),sd=('I','std'),n=('I','size'),g=('g','mean')).reset_index()
    m['sigma']=np.where(m.n>1,m.sd/np.sqrt(m.n),np.nan); return m
def cc_half(T,seed=0,nrep=5,nmin=1):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(nrep):
        h=rng.random(T.fid.max()+1)<.5; a=merged(T[h[T.fid]]); b=merged(T[~h[T.fid]]); m=a.merge(b,on=['H','K','L'])
        out.append((np.corrcoef(m.I_x,m.I_y)[0,1],len(m)))
    return np.mean([o[0] for o in out]),np.std([o[0] for o in out]),int(np.mean([o[1] for o in out]))
def shells(T,nsh=6,seed=0):
    rng=np.random.default_rng(seed); h=rng.random(T.fid.max()+1)<.5; a=merged(T[h[T.fid]]); b=merged(T[~h[T.fid]]); m=a.merge(b,on=['H','K','L']); e=np.quantile(m.g_x,np.linspace(0,1,nsh+1)); r=[]
    for lo,hi in zip(e[:-1],e[1:]):
        k=(m.g_x>=lo)&(m.g_x<=hi); r.append((1/hi,1/lo,int(k.sum()),np.corrcoef(m.I_x[k],m.I_y[k])[0,1]))
    return r
def write_hklf4(T,fn,cell=CELL):
    """unmerged HKLF4. Scale so the 99.9th percentile is ~9999; clip to the format limit."""
    s=9999/max(np.percentile(T.I,99.9),1e-9)
    with open(fn,'w') as f:
        for r in T.itertuples(): f.write('%4d%4d%4d%8.2f%8.2f\n'%(r.h,r.k,r.l,np.clip(r.I*s,-9999,99999),np.clip(r.sig*s,.01,99999)))
        f.write('%4d%4d%4d%8.2f%8.2f\n'%(0,0,0,0,0))
    return s
def write_ins(fn,title,cell=CELL,lam=LAM):
    """minimal SHELX instruction file. Symmetry = Laue class 2/m of the monoclinic metric only (P2/m: LATT 1 + SYMM -X,Y,-Z),
    the same symmetry used for merging; no space group (no screw axis, no glide). UNIT from the formula C9H8O4 and Z=4.
    SFAC uses SHELX built-in X-ray tables: replace with electron scattering factors before refinement."""
    a,b,c,al,be,ga=cell
    open(fn,'w').write(f"TITL {title}\nCELL {lam:.5f} {a} {b} {c} {al} {be} {ga}\nZERR 4 0.004 0.002 0.004 0 0.009 0\n"
        "REM Laue 2/m from the cell metric only (P2/m). No space group assumed.\nREM Electron data: replace SFAC by electron scattering factors.\n"
        "LATT 1\nSYMM -X, Y, -Z\nSFAC C H O\nUNIT 36 32 16\nHKLF 4\nEND\n")
