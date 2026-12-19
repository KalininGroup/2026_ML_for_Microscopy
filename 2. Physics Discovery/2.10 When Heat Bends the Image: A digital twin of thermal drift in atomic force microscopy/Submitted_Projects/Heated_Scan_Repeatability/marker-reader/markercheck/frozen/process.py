"""Numerical excerpts from Study 12B process.py. See sources.json."""

import numpy as np
from .moment import lowpass,PRIOR,SD,response

H=np.arange(268)

def measured(y):
    assert y.shape==(268,4) and np.isfinite(y).all()
    mean=y.mean(1)-y[0].mean()
    i=np.maximum(0,H-1)
    return mean[i]+.6*(mean[i]-mean[np.maximum(0,i-5)])

def low_rank(m,onset,sigma):
    """Exact aggregation of the discrete physical prior. One factor per distinct temporal term."""
    series={t:lowpass(m,t) for t in (6,12,20,38,60,100,150,26,56,112)}
    us=np.stack([m-series[t] for t in (26,56,112)],axis=1)
    ds=np.stack([series[i]-series[j] for i in (6,12,20) for j in (38,60,100,150)],axis=1)
    # Differential means cancel between the two mechanical signs. Scanner means do not.
    center=us.mean(axis=1)
    mean=m[:,None]*PRIOR[0]+center[:,None]*PRIOR[1]
    def scales(X,A):
        return (X[:,None,:,None]*A[None,:,None,:]).reshape(len(m),3,-1)/np.sqrt(X.shape[1])
    frame=[scales(m[:,None],np.diag(SD[0])),scales(us,np.diag(SD[1])),
      scales(us-center[:,None],PRIOR[1,:,None]),
      scales(ds,np.linalg.cholesky(np.diag(SD[2]**2)+np.outer(PRIOR[2],PRIOR[2])))]
    if sigma:
        block=np.zeros((len(m),3,3))
        block[:,2,:]=sigma*response(np.arange(len(m)),onset)/np.sqrt(3.)
        frame.append(block)
    return mean,np.concatenate(frame,axis=2)

def interp(X,t):
    t=np.asarray(t,dtype=float)
    lo=np.floor(t).astype(int);hi=np.ceil(t).astype(int)
    assert lo.min()>=0 and hi.max()<len(X)
    shape=t.shape+(1,)*(X.ndim-1)
    return X[lo]+(X[hi]-X[lo])*(t-lo).reshape(shape)
