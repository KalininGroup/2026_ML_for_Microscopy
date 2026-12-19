from elib import *
from scipy.interpolate import CubicSpline
SIG=10.0**np.arange(-5,1.01,.5); TAU=(3,10,30,100,300); MS=(13,26,64)
def uniform(m,phase=0.):
    s=(N-1)/(m-1); return np.unique(np.clip(np.round(np.linspace(0,N-1,m)+phase*s),0,N-1).astype(int))
def lin(Y,idx):
    W=np.stack([np.interp(X_,idx,e) for e in np.eye(len(idx))]); return Y@W
def cub(Y,idx): return CubicSpline(idx,Y,axis=1)(X_)
def thin(F,k=2000): return F if len(F)<=k else F[np.round(np.linspace(0,len(F)-1,k)).astype(int)]
def rms(R,F): return np.sqrt(((R-F)**2).mean(1))
def mom(F,wide=True):
    F=F.astype("f8"); C=np.cov(F.T); return F.mean(0),(C+100*np.median(np.ptp(F,axis=1))**2 if wide else C)
def pred(Y,i,mu,C,s):
    R=mu+(Y-mu[i])@np.linalg.solve(C[np.ix_(i,i)]+s*np.eye(len(i)),C[i]); R[:,i]=Y; return R
def sigs(Y,i,mu,C,s):
    P=np.linalg.inv(C[np.ix_(i,i)]+s*np.eye(len(i))); D=Y-mu[i]; A=D@P; l=A/np.diag(P)
    return dict(maha=(A*D).sum(1)/len(i),loo=np.sqrt((l**2).mean(1))/np.maximum(np.ptp(Y,axis=1),1e-6))
class GM:
    """F: full training curves; g: group id of each (held-out fifth of each group's rows picks the noise variance and alarm thresholds)."""
    def __init__(s,parts,i,wide=True):
        a=np.concatenate([p[:int(.8*len(p))] for p in parts]); b=np.concatenate([p[int(.8*len(p)):] for p in parts]).astype("f8"); s.i=i
        mu,C=mom(a,wide); s.s=min(SIG,key=lambda g:np.median(rms(pred(b[:,i],i,mu,C,g),b)))
        s.thr={k:np.percentile(v,95) for k,v in sigs(b[:,i],i,mu,C,s.s).items()}; s.mu,s.C=mom(np.concatenate(parts),wide)
    def rec(s,Y): return pred(Y,s.i,s.mu,s.C,s.s)
    def flag(s,Y): q=sigs(Y,s.i,s.mu,s.C,s.s); return {k:q[k]>s.thr[k] for k in q}
class Few:
    """n full curves of the new map (K), optionally mixed with old covariance C0 (without wide offset)."""
    def __init__(s,K,i,C0=None):
        K=K.astype("f8"); n=len(K); w=100*np.median(np.ptp(K,axis=1))**2; s.i=i; fold=np.arange(n)%5; best=(np.inf,)
        def cc(A,t): C=np.cov(A.T)*(1 if C0 is None else len(A)/(len(A)+t)); return A.mean(0),C+(0 if C0 is None else C0*t/(len(A)+t))+w
        P=[(cc(K[fold!=f],t),K[fold==f],t) for t in (TAU if C0 is not None else (0,)) for f in range(5)]
        for t in dict.fromkeys(p[2] for p in P):
            for g in SIG:
                e=np.median(np.concatenate([rms(pred(v[:,i],i,mc[0],mc[1],g),v) for mc,v,tt in P if tt==t]))
                if e<best[0]: best=(e,t,g)
        s.cv,s.t,s.s=best; q=[sigs(v[:,i],i,mc[0],mc[1],s.s) for mc,v,tt in P if tt==s.t]
        s.thr={k:np.percentile(np.concatenate([u[k] for u in q]),95) for k in q[0]}; s.mu,s.C=cc(K,s.t)
    rec=GM.rec; flag=GM.flag
def errs(R,F,M,m):
    """signed errors per curve; M = measure(F)"""
    q=measure(R,m); e=rms(R,F); return dict(rmse=e,rel=100*e/np.ptp(F,axis=1),**{k:q[k]-M[k] for k in q})
def summ(e,ok):
    o={}
    for k,v in e.items():
        a=np.abs(v[ok]); o[k]=np.median(a); o[k+"_p95"]=np.percentile(a,95)
        if k not in("rmse","rel"): o[k+"_bias"]=np.median(v[ok])
    o["rmse_all"]=np.median(e["rmse"]); return o
