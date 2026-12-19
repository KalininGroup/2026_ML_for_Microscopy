"""Gaussian reconstruction (same maths as common/p13_t114_pod.py) that only ever receives kept samples. DEV only."""
import sys,pathlib,numpy as np; sys.path.insert(0,str(pathlib.Path(__file__).parent.parent/"common"))
from scipy.linalg import qr
from score114 import curves,uniform,errors,N
X=np.arange(N); SIG=10.0**np.arange(-5,1.01,.5); KEYS=("rmse","peak","adhesion")
def lin(Y,idx):
    W=np.stack([np.interp(X,idx,e) for e in np.eye(len(idx))]); return Y@W
def qr_pos(F,m):
    C=np.cov((F-F.mean(0)).T); w,V=np.linalg.eigh(C); return np.sort(qr(V[:,::-1][:,:m].T,pivoting=True)[2][:m])
class G:
    def __init__(s,F,r,m,pos,sig=None,positions=None):
        """F training curves, r their rows. sig2 chosen on the last ~20 % of the training rows."""
        s.idx=np.asarray(positions) if positions is not None else (uniform(m) if pos=="u" else qr_pos(F,m))
        u=np.unique(r); cut=u[int(.8*len(u))]; a,b=r<cut,r>=cut
        ia=s.idx if (pos=="u" or positions is not None) else qr_pos(F[a],m)
        mu,C=F[a].mean(0),np.cov(F[a].T)
        s.sig=sig or min(SIG,key=lambda g:np.median(errors(s._p(F[b][:,ia],ia,mu,C,g),F[b])["rmse"]))
        s.mu,s.C=F.mean(0),np.cov(F.T); s.P=np.linalg.inv(s.C[np.ix_(s.idx,s.idx)]+s.sig*np.eye(len(s.idx)))
        # alarm thresholds: 95th percentile on inner held-out rows, model fitted on the other inner rows
        t=object.__new__(G); t.idx,t.sig,t.mu,t.C=ia,s.sig,mu,C; t.P=np.linalg.inv(C[np.ix_(ia,ia)]+s.sig*np.eye(len(ia)))
        s.thr={k:np.percentile(v,95) for k,v in t.signals(F[b][:,ia]).items()}
    @staticmethod
    def _p(Y,i,mu,C,g):
        R=mu+(Y-mu[i])@np.linalg.solve(C[np.ix_(i,i)]+g*np.eye(len(i)),C[i]); R[:,i]=Y; return R
    def pred(s,Y): return s._p(Y,s.idx,s.mu,s.C,s.sig)
    def signals(s,Y):
        D=Y-s.mu[s.idx]; A=D@s.P; loo=A/np.diag(s.P)
        return dict(maha=(A*D).sum(1)/len(s.idx), loo_rel=np.sqrt((loo**2).mean(1))/np.ptp(Y,axis=1), loo_max=np.abs(A/np.sqrt(np.diag(s.P))).max(1))
def folds(r,gap=0):
    for k in range(5):
        te=(r>=14*k)&(r<14*k+14); tr=(r<14*k-gap)|(r>=14*k+14+gap); yield tr,te
def boot(d,r,n=2000,seed=0):
    """difference of medians: caller passes d=(a,b); resample 7-row blocks"""
    b=r//7; u=np.unique(b); rng=np.random.default_rng(seed); ix=[np.flatnonzero(b==q) for q in u]; o=[]
    for _ in range(n):
        j=np.concatenate([ix[q] for q in rng.integers(len(u),size=len(u))]); o.append(np.median(d[0][j])-np.median(d[1][j]))
    return np.percentile(o,[2.5,97.5])
def auc(s,y):
    if y.sum()<5 or (~y).sum()<5: return np.nan
    from scipy.stats import rankdata
    k=rankdata(s); return (k[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum())
