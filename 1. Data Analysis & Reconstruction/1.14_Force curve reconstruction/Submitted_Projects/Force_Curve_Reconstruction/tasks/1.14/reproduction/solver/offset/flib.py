"""A1 with protection against a constant force offset. ../a/a.py is imported unchanged."""
import os; [os.environ.setdefault(k,"3") for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS")]
import sys,pathlib; sys.dont_write_bytecode=True; HERE=pathlib.Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent/"common"),str(HERE.parent/"a")]; OUT=HERE/"out"; OUT.mkdir(exist_ok=True)
import numpy as np, a
from scipy.linalg import cho_factor, cho_solve
from score114 import curves, errors, uniform
N=150; X=np.arange(N); KEYS=("rmse","peak","adhesion","adh_area_rel"); BW=np.r_[0:31,142:150]
SIG=a.SIG; rng_=a.rng_
def lin(Y,i): return np.stack([np.interp(X,i,y) for y in Y])
class Wide(a.Gauss):
    """mode 'wide': every class allows any constant offset; mode 'gate': each class with and without an extra offset, equal prior weight."""
    def __init__(s,T,K=8,mode="wide"):
        super().__init__(T,K); R=np.median(rng_(T))
        if mode=="wide": s.comp=[(n,mu,C+100*R**2) for n,mu,C in s.comp]
        if mode=="gate": s.comp=[(n/2,mu,C) for n,mu,C in s.comp]+[(n/2,mu,C+R**2) for n,mu,C in s.comp]
    def loglik(s,Y,idx,sig):
        """log density of the kept points of each curve (for choosing shift and scale)"""
        L=[]
        for n,mu,C in s.comp:
            cf=cho_factor(C[np.ix_(idx,idx)]+sig*s.v*np.eye(len(idx)),lower=True); d=Y-mu[idx]; L.append(np.log(n/s.tot)-np.log(np.diag(cf[0])).sum()-.5*(d.T*cho_solve(cf,d.T)).sum(0))
        L=np.array(L); m=L.max(0); return m+np.log(np.exp(L-m).sum(0))
def fit(T,idx,mode="wide",K=8):
    """noise variance chosen exactly as in a.py: 4 contiguous inner blocks of the training curves"""
    T=np.asarray(T,float); n=len(T); E={g:np.empty(n) for g in SIG}
    for b in np.array_split(np.arange(n),4):
        M=Wide(T[np.setdiff1d(np.arange(n),b)],K,mode)
        for g in SIG: E[g][b]=np.sqrt(((M.predict(T[np.ix_(b,idx)],idx,g)-T[b])**2).mean(1))/rng_(T[b])
    M=Wide(T,K,mode); M.sig=min(SIG,key=lambda g:np.median(E[g])); return M
def positions_wide(m,T,W=100.):
    """a.positions with the offset assumption: every covariance (relative units, incl. max and min) gets + W"""
    j,c=a.joint_cov,a.comp_covs
    try:
        a.joint_cov=lambda T,weight=True:j(T,weight)+W
        def cc(T,K,seed=0,tau=30):
            a.joint_cov=j; o=[(n,C+W) for n,C in c(T,K,seed,tau)]; a.joint_cov=lambda T,weight=True:j(T,weight)+W; return o
        a.comp_covs=cc; return a.positions(m,T)
    finally: a.joint_cov,a.comp_covs=j,c
def sub_model(T,idx,keep):
    """subtract the mean of the kept points in `keep`, also from training curves; returns Y -> reconstruction"""
    c=np.flatnonzero(np.isin(idx,keep))
    if not len(c): return None
    T0=T-T[:,idx[c]].mean(1,keepdims=True); M=fit(T0,idx,"plain")
    def f(Y): b=Y[:,c].mean(1,keepdims=True); return M.predict(Y-b,idx,M.sig)+b
    return f
def align(M,Y,idx,shifts=range(-6,7),gains=np.exp(np.linspace(np.log(.4),np.log(2.5),41))):
    """one shift and one scale for a whole block of curves, from kept points only"""
    best=(-np.inf,)
    for s in shifts:
        j=(idx-s)%N; o=np.argsort(j)
        for g in gains:
            l=np.mean(np.maximum(M.loglik(Y[:,o]/g,j[o],M.sig),-1e4))-len(idx)*np.log(g)
            if l>best[0]: best=(l,s,g)
    _,s,g=best; j=(idx-s)%N; o=np.argsort(j); R=np.roll(M.predict(Y[:,o]/g,j[o],M.sig),s,1)*g; R[:,idx]=Y; return R,s,g
