"""The stopping rule sees only acquired frames and relative commands."""
import numpy as np
from itertools import product
from collections import Counter
from combined import drive

Z=(0,0,0)
SIDES=tuple(tuple(d if i==k else 0 for i in range(3)) for k in range(3)for d in (-1,1))
def add(p,q):return (p[0]+q[0],p[1]+q[1],p[2]+q[2])
def features(x):
    # Local log contrasts against the current frame. The mask is carried explicitly.
    scales=np.logaddexp(x[...,1:17:4],x[...,2:17:4])
    return np.concatenate([x[...,[0,17,18]],scales,x[...,1:9]],axis=-1)

def vector(pivot,others,mask):
    p=features(pivot)
    delta=(p[...,None,:]-features(others))*mask[...,None]
    return np.concatenate((mask,delta.reshape((*p.shape[:-1],-1))),axis=-1).astype('float32')

def score(model,x):
    # sklearn trees compare float32 inputs with double thresholds.
    if x.ndim==1:return float(score(model,x[None,:])[0])
    rows=np.arange(len(x))[:,None]
    nodes=np.broadcast_to(model['roots'],(len(x),len(model['roots'])))
    for i in range(32):
        cols=model['feature'][nodes]
        if (cols<0).all():break
        smaller=x[rows,np.maximum(cols,0)]<=model['threshold'][nodes]
        nodes=np.where(cols<0,nodes,np.where(smaller,model['left'][nodes],model['right'][nodes]))
    assert (model['feature'][nodes]<0).all()
    return model['value'][nodes].mean(axis=1)

def eligible(obs,p,high):
    y=obs[p]
    if y[0]<high:return
    q=[obs.get(add(p,d))for d in SIDES]
    if any(q[k]is None and q[k+1]is None for k in (0,2,4)):return
    if any(t is not None and t[0]>=y[0]for t in q):return
    return q

def describe(y,q):
    seen=np.array([t is not None for t in q],dtype=bool)
    vec=vector(y,np.stack([t if t is not None else y for t in q]),seen)
    return vec,int(seen.sum()),int(seen[0]and seen[1]),int(all(t is None or t[17]<y[17]for t in q))

