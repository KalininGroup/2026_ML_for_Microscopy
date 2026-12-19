"""Falsification probes. Deliberately include unresolved alternatives."""
import importlib,sys,os
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter as gf
from cases import make
def assess(name,a,truth,ok,predict):
    y,v=predict(a)
    k=y.shape[1]
    d=np.linalg.norm(y[:,:,None,:]-truth[:,None,:,:],axis=-1)
    good=(d<=4)&v[:,:,None]&ok[:,None,:]
    I,J=linear_sum_assignment(-good.sum(axis=0))
    tp=good[:,I,J].sum()
    print(name,'K',k,'truth',truth.shape[1],'tp',tp,'fp',v.sum()-tp,'fn',ok.sum()-tp,
          'med',np.round(np.nanmedian(np.where(v[:,:,None],y,np.nan),axis=0),1).tolist()[:7],flush=True)

def examples(seed):
    rng=np.random.default_rng(seed)
    y,x=np.indices((256,256),dtype='f')
    n=24
    s=np.linspace(-1,1,n)
    def blob(p,w):
        return np.exp(-.5*((y-p[0])**2+(x-p[1])**2)/w**2)
    def scan(X,widths,noise=.06,signs=None):
        return np.array([noise*rng.normal(size=x.shape)+
            sum(blob(p,w)*(signs[k] if signs else 1) for k,(p,w) in enumerate(zip(q,widths)))
            for q in X],dtype='f')
    u=np.array([[47,62],[76,158],[161,51],[171,147],[110,213]])
    X=u+np.c_[s*6,7*np.cos(5*s)][:,None,:]
    ok=np.ones(X.shape[:2],bool)
    yield 'noiseless',scan(X,[2,3,5,7,9],0),X,ok
    yield 'widths',scan(X,[1.7,2.1,3,9,12]),X,ok
    yield 'short',scan(X[:6],[2.5,4,5,6,9]),X[:6],ok[:6]
    for sep in (16,22):
        q=X[:,:1]+[[0,0],[0,sep]]
        yield 'near'+str(sep),scan(q,[4,4]),q,ok[:,:2]
    q=X[:,:2].copy()
    q[n//2:]+=[14,11]
    yield 'step',scan(q,[5,6]),q,ok[:,:2]
    q=X[:,:2]
    for scale in (10,16,24):
        a=scan(q,[5,5])
        for i in range(6,14):
            a[i]+=1.5*blob(q[i,0]+[scale,1],4)
        yield 'decoy'+str(scale),a,q,ok[:,:2]
    a=scan(q,[5,6])
    a[6:14]=scan(q[6:14]+[13,10],[5,6])
    gate=ok[:,:2].copy()
    gate[6:14]=False
    yield 'substitute',a,q,gate
    a=scan(q,[6,6])
    a[1::2]=rng.normal(size=a[1::2].shape)*.1
    yield 'unpaired',a,X[:,:0],ok[:,:0]
    a=scan(q,[5,6])
    a[n//2:]=scan(q[n//2:]+[6,1],[5,6])
    a[6:18]=0
    gate=ok[:,:2].copy()
    gate[6:18]=False
    q=q.copy()
    q[n//2:]+=[6,1]
    yield 'gap',a,q,gate
    bg=gf(rng.normal(size=x.shape),3)
    a=np.stack([bg+rng.normal(size=x.shape)*.04 for i in s]).astype('f')
    yield 'texture',a,X[:,:0],ok[:,:0]
    yield 'edge',scan(q*0+[[7,45],[230,232]],[4,5]),q*0+[[7,45],[230,232]],ok[:,:2]
if __name__=='__main__':
    predict=importlib.import_module(sys.argv[1]).predict
    seed=int(sys.argv[2]) if len(sys.argv)>2 else 677
    for name,a,xy,v in examples(seed):
        assess(name,a,xy,v,predict)
