"""Parameter-free medoid vote over complete movies. No access to images or labels."""
import hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment
def stable(y):
    return hashlib.sha256(np.nan_to_num(y,nan=-1.).astype('<f8').tobytes()).digest()
def integrate(predictions):
    """List of 2 or 3 (yx,valid) predictions, same frames. Return yx,valid."""
    if len(predictions) not in (2,3): raise ValueError("Require two or three methods")
    ys=sorted([np.where(v[...,None],p,np.nan) for p,v in predictions],key=stable)
    scores=np.zeros(len(ys))
    witnesses=[np.zeros(y.shape[:2],bool) for y in ys]
    for i,u in enumerate(ys):
        for j in range(i):
            w=ys[j]
            close=np.linalg.norm(u[:,:,None]-w[:,None],axis=3)<=4
            a,b=linear_sum_assignment(close.sum(0),maximize=True)
            agree=close[:,a,b]
            denom=np.isfinite(u[...,0]).sum()+np.isfinite(w[...,0]).sum()
            value=2*agree.sum()/denom if denom else 1.
            scores[[i,j]]+=value
            witnesses[i][:,a]|=agree
            witnesses[j][:,b]|=agree
    # Ties prefer more active tracks (avoid forcing a merge), then stable hash.
    index=max(range(len(ys)),key=lambda i:(scores[i],np.isfinite(ys[i][...,0]).any(0).sum()))
    ok=witnesses[index]
    keep=ok.any(0)
    return np.where(ok[...,None],ys[index],np.nan)[:,keep],ok[:,keep]
