"""On the same first field, replay equivalent inputs and compare modulo column order."""
import os
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from candidate import predict

def main():
    a=np.load(os.environ['OLD']+'/trace.npy',mmap_mode='r')
    base=np.load('positions.npz')
    y,v=base['yx'],base['valid']
    for name,p,x,axes in [
        ('swap repeats',np.arange(len(a))^1,a,slice(None)),
        ('reverse bias',np.arange(len(a)).reshape(-1,2)[::-1].ravel(),a,slice(None)),
        ('negative gain',np.arange(len(a)),-2*a,slice(None)),
        ('transpose',np.arange(len(a)),a.transpose(0,2,1),slice(None,None,-1))]:
        q,m=predict(x[p])
        q=q[np.argsort(p),:,axes]
        m=m[np.argsort(p)]
        i,j=linear_sum_assignment(cdist(np.nanmedian(y,0),np.nanmedian(q,0)))
        overlap=v[:,i]&m[:,j]
        err=np.linalg.norm(y[:,i]-q[:,j],axis=2)[overlap]
        print(name,'K',q.shape[1],'accepted',m.sum(),'overlap',overlap.sum(),
              'max px',round(float(err.max()),7),'median px',round(float(np.median(err)),7),flush=True)
        if name!='transpose':
            assert q.shape==y.shape and np.array_equal(v[:,i],m[:,j]) and err.max()<1e-4
if __name__=='__main__': main()
