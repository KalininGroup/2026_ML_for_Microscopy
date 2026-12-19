import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from stemsim import *
def cdist(u,v): return (u-v+0.5)%1-0.5
def columns(fr,els,tol=0.02):
    cols=[]
    for p,e in zip(fr[:,:2],els):
        for c in cols:
            if np.all(np.abs(cdist(c[0],p))<tol): c[1]+=Z[e]**1.7; break
        else: cols.append([p.copy(),Z[e]**1.7])
    return cols
def translations(cols,tol=0.03):
    P=np.array([c[0] for c in cols]); W=np.array([c[1] for c in cols]); cands=set()
    for N in (2,3,4,5,6):
        for i in range(N):
            for j in range(N): cands.add((round(i/N,6),round(j/N,6)))
    ok=[]
    for tr in cands:
        if tr==(0,0): continue
        good=True
        for p,w in zip(P,W):
            q=p+np.array(tr); dd=np.abs(cdist(P,q)).max(axis=1); k=np.argmin(dd)
            if dd[k]>tol or abs(W[k]-w)>0.02*w: good=False;break
        if good: ok.append(tr)
    return ok
def prim_basis(L,A,els,fr):
    cols=columns(fr,els); ok=translations(cols)
    a,b,g=L[0],L[1],np.deg2rad(A[2]); a1=np.array([a,0]); a2=np.array([b*np.cos(g),b*np.sin(g)]); M=np.array([a1,a2])
    pts=[]
    for i in range(-3,4):
        for j in range(-3,4):
            for tt in [(0,0)]+ok:
                v=i*a1+j*a2+np.array(tt)@M; n=np.linalg.norm(v)
                if n>1e-6: pts.append((n,v))
    pts.sort(key=lambda x:x[0]); v1=pts[0][1]
    v2=next(v for n,v in pts if abs(v1[0]*v[1]-v1[1]*v[0])>1e-3)
    return v1,v2,1+len(ok)
