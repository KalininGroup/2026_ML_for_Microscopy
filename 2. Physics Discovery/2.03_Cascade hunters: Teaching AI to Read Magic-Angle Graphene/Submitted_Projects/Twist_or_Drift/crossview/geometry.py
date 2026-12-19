"""Cross-view shape prediction with strictly isolated zoom-gate test bands."""
from pathlib import Path
import numpy as np
import sys,json,time,hashlib
HERE=Path(__file__).resolve().parent
for root in (HERE.parent,HERE.parent.parent):
    for sub in ('src','study','extension'):
        if (root/sub).exists():sys.path.insert(0,str(root/sub))
from chreal.panels import PAIRS,load_panel,nominal_nu
from chreal.engine import prep_maps,nearest_index
from chreal.realfit import select,make_search
from chreal.library import Library
from registered import coords
KEYS=list(PAIRS.keys())
SEED=7492136
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.partial')
    t.write_text(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n')
    t.replace(p)

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-30)

def loss(p,y):
    return 1.-np.maximum(np.sum(p*y,axis=-1),0.)**2

class Field:
    def __init__(self,key):
        self.key=key
        self.A,self.B=[load_panel(key,k) for k in PAIRS[key]]
        self.bias,self.gate,self.X,self.nu=select(self.B,e_hi=35. if key==KEYS[0] else 10.)
        self.S=make_search(self.B,self.bias,self.gate)
        self.bi=np.searchsorted(self.B['bias'],self.bias)
        self.gi=np.searchsorted(self.B['gate'],self.gate)
        assert np.array_equal(self.cut(self.B['didv']),self.X)
        self.pivot=float(self.nu.mean())
        self.folds=int(np.floor(np.ptp(self.nu)/.45))
        assert self.folds==(8 if key==KEYS[0] else 3)
        self.edges=np.linspace(self.nu[0],self.nu[-1],1+self.folds)
        self.bands=np.searchsorted(self.edges[1:-1],self.nu,side='right')
        self.evaluation=self.bands[None,:]==np.arange(self.folds)[:,None]
        assert np.all(self.evaluation.sum(0)==1)
        self.cols=np.arange(len(self.nu))
    def cut(self,x):
        return x[...,self.bi[:,None],self.gi[None,:]]
    def masks(self,gap=.10):
        W=(self.nu[None,:]<self.edges[:-1,None]-gap-1.e-12)|(self.nu[None,:]>=self.edges[1:,None]+gap-1.e-12)
        W&=~self.evaluation
        assert np.all(W.sum(1)>0) and not (W&self.evaluation).any()
        return W
    def transform(self,z):
        return prep_maps(z,self.S.Q)
    def describe(self,W):
        return dict(panel=self.B['key'],filling=self.nu.tolist(),bands=self.bands.tolist(),
                    pivot=self.pivot,bias_bounds=self.bias[[0,-1]].tolist(),n_bias=len(self.bias),
                    train=W.sum(1).tolist(),test=self.evaluation.sum(1).tolist(),edges=self.edges.tolist())

def within(h,target,W):
    """target has shape (batch, zoom column, bias). Use training data only."""
    pred={k:np.full_like(target,np.nan) for k in ('mean','interpolation')}
    for tr,va in zip(W,h.evaluation):
        ix=np.flatnonzero(tr)
        x=h.nu[ix];t=np.clip(h.nu[va],x[0],x[-1])
        j,r=coords(x,t)
        pred['interpolation'][:,va,:]=unit(target[:,ix[j]]*(1.-r[:,None])+target[:,ix[j+1]]*r[:,None])
        pred['mean'][:,va,:]=unit(target[:,tr].mean(1,keepdims=True))
    assert all(np.isfinite(v).all() for v in pred.values())
    return pred

class Alignment:
    def __init__(self,h,src):
        self.h=h;self.src=src
        self.de=np.linspace(-3.,3.,25)
        self.maps=np.array([(o,r) for o in np.linspace(-.25,.25,21) for r in np.linspace(.84,1.16,17)])
        self.M=len(self.maps);self.count=self.M*len(self.de)
        self.origin=int(np.argmin(abs(self.de))*self.M+np.argmin(((self.maps-[0.,1.])**2).sum(1)))
        self.v=h.bias[None,:]+self.de[:,None]
        self.nu=h.pivot+self.maps[:,0:1]+self.maps[:,1:]*(h.nu[None,:]-h.pivot)
        self.J,self.W=coords(nominal_nu(src),self.nu)
        self.I,self.E=coords(src['bias'],self.v)
    def grid(self,obs,target,xp=np):
        """Training-independent loss per transformation and column, in double precision."""
        B=len(target);N=target.shape[1];NE=len(self.de);C=obs.shape[-1]
        cast=lambda x:xp.asarray(x,dtype=xp.float64)
        T=cast(target)
        ob=cast(obs)
        Q=cast(self.h.S.Q)
        E=cast(self.E)
        I=xp.asarray(self.I)
        X=ob[:,I,:]*(1.-E[:,:,None])+ob[:,I+1,:]*E[:,:,None]
        X=xp.ascontiguousarray(X.transpose(0,1,3,2))
        X-=((X@Q)@Q.T)
        norm=(X*X).sum(-1)
        prod=(X[:,:,:-1]*X[:,:,1:]).sum(-1)
        scores=T[:,None]@X.transpose(0,1,3,2)
        J=xp.asarray(self.J)
        l=1.-cast(self.W);r=cast(self.W)
        cols=xp.arange(N)[None,:]
        d=norm[:,:,J]*(l*l)+norm[:,:,J+1]*(r*r)+2.*prod[:,:,J]*(l*r)
        dot=scores[:,:,cols,J]*l+scores[:,:,cols,J+1]*r
        return (1.-xp.maximum(dot,0.)**2/xp.maximum(1.e-60,d)).reshape(B,self.count,N)
    def decode(self,c):
        iu,ig=divmod(int(c),self.M)
        return [float(self.de[iu]),*self.maps[ig].tolist()]
    def predict(self,obs,winner):
        i,j=winner//self.M,winner%self.M
        b=np.arange(len(obs))[:,None,None]
        Y=obs.transpose(0,2,1)
        c=self.h.cols
        k,w=self.J[j,c],self.W[j,c,None]
        i0,e=self.I[i],self.E[i]
        # Form a unit spectrum from a single fitted combination per held-out column.
        def v(key):
            return Y[b,key[:,:,None],i0]*(1.-e)+Y[b,key[:,:,None],i0+1]*e
        T=v(k)*(1.-w)+v(k+1)*w
        return self.h.transform(T.transpose(0,2,1))
    def literal(self,A,Y,code):
        i,j=divmod(int(code),self.M)
        x=np.array([np.interp(self.v[i],self.src['bias'],q) for q in A.T])
        z=np.array([np.interp(self.nu[j],nominal_nu(self.src),q) for q in x.T])
        X=z-self.h.S.Q@(self.h.S.Q.T@z)
        return loss(unit(X.T),Y)
    def fit(self,obs,T,W,xp=np,check=False):
        h=self.h
        D=self.grid(obs,T,xp)
        weights=xp.asarray((W/W.sum(1,keepdims=True)).T,order='C')
        train=D@weights
        idx=train.argmin(1)
        if xp is not np:
            event=xp.cuda.Event(block=True,disable_timing=True);event.record();event.synchronize()
            idx=idx.get()
        code=idx[:,h.bands]
        X=self.predict(obs,code)
        err=loss(X,T)
        test=D[xp.arange(len(obs))[:,None],xp.asarray(code),xp.asarray(h.cols)]
        diff=float(np.max(abs((test if xp is np else test.get())-err)))
        assert diff<1e-8,diff
        if check:
            grid=D[0] if xp is np else D[0].get()
            samples=np.unique([*idx[0],self.origin,*np.random.default_rng(SEED).integers(self.count,size=12)])
            for q in samples:
                diff=max(diff,float(np.max(abs(self.literal(obs[0],T[0],q)-grid[q]))))
            assert diff<1.e-9,diff
        identity=self.predict(obs,np.full_like(code,self.origin))
        return X,identity,idx,diff

def summarize(h,T,pred):
    out={}
    for k,Y in pred.items():
        v=loss(Y,T)
        assert np.isfinite(v).all() and v.min()>-1.e-7 and v.max()<=1.00001
        out[k]=dict(loss=v.mean(1).tolist(),bands=np.stack([v[:,m].mean(1) for m in h.evaluation],1).tolist())
    return out
