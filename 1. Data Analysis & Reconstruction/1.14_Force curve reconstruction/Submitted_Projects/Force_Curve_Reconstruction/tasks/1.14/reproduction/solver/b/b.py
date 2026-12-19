"""Finalist 1 (agent b): kernel-corrected linear reconstruction, uniform positions. Own kept samples only. numpy + scipy.
curve = linear conditional Gaussian(kept) + RBF kernel correction(kept); kept samples are put back exactly.
train: full curves (n x 150) in row order. The last 1000 curves (with a 200-curve gap) choose the noise variance, kernel width and ridge."""
import numpy as np
from scipy.linalg import qr, cho_factor, cho_solve
N=150; NC=1200
def positions(m,train=None): return np.unique(np.round(np.linspace(0,N-1,m)).astype(int))
def positions_qr(m,train):
    Vt=np.linalg.svd(train-train.mean(0),full_matrices=False)[2]
    return np.sort(qr(Vt[:m],pivoting=True,mode="economic")[2][:m])
def _w(F): w=1/np.ptp(F,axis=1)**2; return w/w.mean()
def _rel(R,F,idx): h=np.setdiff1d(np.arange(N),idx); return np.median(np.sqrt(((R-F)[:,h]**2).sum(1)/N)/np.ptp(F,axis=1))
def _d2(A,B): return np.maximum((A*A).sum(1)[:,None]+(B*B).sum(1)-2*A@B.T,0)
class Lin:
    def __init__(s,X,Y):
        w=_w(Y)[:,None]; s.mx=(w*X).mean(0); s.my=(w*Y).mean(0); A=X-s.mx; s.Cxx=(w*A).T@A/(len(X)-1); s.Cyx=(w*(Y-s.my)).T@A/(len(X)-1)
    def __call__(s,X,sig): return s.my+(X-s.mx)@np.linalg.solve(s.Cxx+sig*np.eye(len(s.Cxx)),s.Cyx.T)
class Ker:
    def __init__(s,X,E,Y,l,seed,nc=NC):
        s.s=X.std(); s.c=X[np.random.default_rng(seed).choice(len(X),min(nc,len(X)),replace=False)]/s.s; s.h=np.median(_d2(s.c,s.c))*l
        K=s.k(X); w=_w(Y)[:,None]; s.A=(K*w).T@K; s.b=(K*w).T@E; s.Kc=s.k(s.c*s.s); s.n=len(X)
    def k(s,Z): return np.exp(-_d2(Z/s.s,s.c)/s.h)
    def coef(s,a): return np.linalg.solve(s.A+a*s.Kc+1e-7*s.n*np.eye(len(s.A)),s.b)
def fit(train,idx,seed=1,nc=NC):
    I,V=train[:-1200],train[-1000:]; XI,XV=I[:,idx],V[:,idx]; gi=Lin(XI,I)
    sig=min(10.0**np.arange(-5,1.01,.5),key=lambda s:_rel(gi(XV,s),V,idx)); bV=gi(XV,sig); EI=I-gi(XI,sig); g=[]
    for l in(.03,.1,.3,1):
        k=Ker(XI,EI,I,l,0,nc); KV=k.k(XV); g+=[(_rel(bV+KV@k.coef(a),V,idx),l,a) for a in(1e-3,1e-2,.1,1)]
    _,l,a=min(g); X=train[:,idx]; gt=Lin(X,train); k=Ker(X,train-gt(X,sig),train,l,seed,nc)
    G=np.linalg.solve(gt.Cxx+sig*np.eye(len(idx)),gt.Cyx.T)
    return dict(mx=gt.mx,my=gt.my,G=G,c=k.c*k.s,s=k.s,h=k.h,coef=k.coef(a),choice=(sig,l,a))
def predict(M,Y,idx):
    R=M["my"]+(Y-M["mx"])@M["G"]+np.exp(-_d2(Y/M["s"],M["c"]/M["s"])/M["h"])@M["coef"]; R[:,idx]=Y; return R
def fit_predict(train,kept_values,idx): return predict(fit(np.asarray(train,float),np.asarray(idx)),np.asarray(kept_values,float),np.asarray(idx))
def size_bytes(M,dtype=4): return dtype*sum(np.size(M[k]) for k in("mx","my","G","c","coef"))
