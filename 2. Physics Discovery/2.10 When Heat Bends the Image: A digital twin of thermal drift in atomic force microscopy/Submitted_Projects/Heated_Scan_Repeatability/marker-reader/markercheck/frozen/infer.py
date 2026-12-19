"""Numerical excerpts from Study 12B infer.py. See sources.json."""

import numpy as np
from .camera import X,Y,BORDER,camera

def centroid(values,ids):
    if len(ids)==31:return camera(values)
    ix=np.asarray(ids)
    if values.shape!=(len(ix),31) or not np.isfinite(values).all():return None
    shift=np.median(values[BORDER[ix]])
    w=np.maximum(0.,values-shift)
    w[w<1.2]=0.
    total=w.sum()
    if not (230.<total*(31/len(ix))<600. and w.max()>4.):return None
    loc=np.array([-np.sum(w*X[ix])/total,-np.sum(w*Y[ix])/total,shift])
    if np.max(abs(loc[:2]))>225.:return None
    return loc

def locate(values,ids,kind):
    loc=centroid(values,ids)
    if loc is None or kind=='centroid':return loc
    assert kind=='profile'
    idx=np.asarray(ids)
    dt=(np.arange(values.size)+.5-values.size/2)*(4/961.)
    x=X[idx].ravel();y=Y[idx].ravel()
    p=np.r_[loc,0.]
    for _ in range(6):
        xx=x+p[0]; yy=y+p[1]
        model=8*np.exp(-(xx**2+yy**2)/(2*65.**2))
        A=np.column_stack([-xx*model/65.**2,-yy*model/65.**2,np.ones(len(x)),dt])
        r=values.ravel()-(model+p[2]+dt*p[3])
        V=A.T@A
        if not np.isfinite(V).all() or np.linalg.cond(V)>1.e9:return None
        p+=np.linalg.solve(V,A.T@r)
    return p[:3] if np.isfinite(p).all() and np.max(abs(p[:2]))<=225 else None
