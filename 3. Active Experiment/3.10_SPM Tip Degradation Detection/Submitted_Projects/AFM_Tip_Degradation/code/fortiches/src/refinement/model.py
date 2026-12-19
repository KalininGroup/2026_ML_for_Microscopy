from .features import describe
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.ndimage import minimum_filter1d
@lru_cache
def weights():
    with np.load(Path(__file__).with_name('model.npz')) as w:return dict(w)
def predict(x):
    if x.shape!=(865,) or not np.isfinite(x).all():raise ValueError('invalid descriptors')
    w=weights()
    idx=w['roots'].copy()
    while True:
        nodes=w['nodes'][idx]
        active=nodes[:,0]>=0
        if not active.any():return nodes[:,4:].mean(0)
        a=nodes[active]
        idx[active]=np.where(x[a[:,0].astype(int)]<=a[:,1],a[:,2],a[:,3])
def disk(image,r):
    if not np.isfinite(r) or not 0<=r<=40 or image.ndim!=2:raise ValueError('invalid disk')
    out=image.copy()
    for dy in range(min(int(r)+1,len(image))):
        dx=int(np.sqrt(r*r-dy*dy))
        v=minimum_filter1d(image,size=2*dx+1,axis=1,mode='nearest')
        if not dy:out=v
        else:
            np.minimum(out[dy:],v[:-dy],out=out[dy:])
            np.minimum(out[:-dy],v[dy:],out=out[:-dy])
    return out
def estimate(z,t,p):
    if z.shape!=(1024,1024) or not np.isfinite(z).all() or not 0<=t<1024:raise ValueError('invalid fracture')
    g=np.stack([predict(describe(z[:96],z[i-96:i],p)) for i in np.linspace(min(t+96,1024),1024,4,dtype=int)])
    return g.mean(0)
